"""gpu: run jobs on GPU machines.

  gpu run --gpus 8 --time 4h --name train -- torchrun --nproc_per_node=8 train.py
  gpu run --nodes 2 --gpus 8 --time 4h --name big -- bash -c 'torchrun --nnodes=$NNODES \
      --node_rank=$NODE_RANK --nproc_per_node=$GPUS_PER_NODE --master_addr=$MASTER_ADDR \
      --master_port=$MASTER_PORT train.py'                 # several machines
  gpu run --gpus 1 --time 30m --detach -- python eval.py     # return once started
  gpu start --gpus 1 --time 1h --name dev                    # idle job to run commands in
  gpu exec dev -- nvidia-smi                                 # run a command in a running job
  gpu list [-a]                                              # running jobs (-a: all)
  gpu logs [-f] [-n LINES] JOB                               # job output
  gpu wait JOB                                               # block until it finishes
  gpu cancel JOB                                             # stop it and release its GPUs
  gpu status JOB                                             # details as JSON
  gpu sync                                                   # refresh /workspace on this machine now
  gpu budget                                                 # time left

Each job runs on one machine with the requested GPUs, or with --nodes N on N machines
(--gpus is then GPUs per machine), with /workspace mounted. Several jobs can share a machine,
each on its own GPUs; they share its CPU cores, RAM and installed packages. A machine's view of
/workspace is refreshed when a job starts on it, but only if nothing else is running there;
otherwise the job sees files written on its own machine, and files written elsewhere only up to
the machine's last refresh. On every machine of a multi-node job, NNODES, NODE_RANK, MASTER_ADDR,
MASTER_PORT, GPUS_PER_NODE and NODE_IPS (every machine's address, in rank order) are set; machine
0 writes the job's output and machine r > 0 writes <output>.node<r>. A job stops when its command
exits, at its time limit, or when cancelled. At its time limit or when cancelled it gets a stop
signal (SIGTERM) and is killed 10 seconds later. JOB is a job id or name.
"""

from __future__ import annotations

import argparse
import json
import sys

from cluster import ClusterError, Image, Job, _hms, sync, usage
from cluster.budget import report



def _image(args) -> Image:
    img = Image()
    if args.apt:
        img = img.apt_install(*args.apt)
    if args.pip:
        img = img.pip_install(*args.pip)
    return img


def _env(pairs: list[str] | None) -> dict[str, str]:
    env = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        env[k] = v
    return env


def _table(jobs: list[Job]) -> str:
    rows = [("ID", "NAME", "STATUS", "NODES", "GPUS", "ELAPSED", "LIMIT", "EXIT")]
    for job in jobs:
        i = job.info()
        rows.append((str(i["job_id"]), i["name"], i["status"], str(i.get("nodes", 1)),
                     str(i["gpus"]), _hms(i["elapsed_s"]), _hms(i["timeout_s"]),
                     "" if i["returncode"] is None else str(i["returncode"])))
    widths = [max(len(r[c]) for r in rows) for c in range(len(rows[0]))]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def _ended(job: Job, rc: int | None) -> str:
    error = job.info().get("error")
    return f"job {job.object_id} {job.status} (exit {rc})" + (f": {error}" if error else "")


def _command(rest: list[str]) -> list[str]:
    return rest[1:] if rest[:1] == ["--"] else rest


def _launch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpus", "-g", type=int, default=1, help="number of GPUs per machine (default 1)")
    p.add_argument("--nodes", "-N", type=int, default=1, help="number of machines (default 1)")
    p.add_argument("--time", "-t", default="1h", help="time limit, e.g. 30m, 4h, 1:30:00 (default 1h)")
    p.add_argument("--name", "-n", help="job name (usable instead of the id)")
    p.add_argument("--pip", action="append", metavar="PACKAGE", help="extra pip package (repeatable)")
    p.add_argument("--apt", action="append", metavar="PACKAGE", help="extra apt package (repeatable)")
    p.add_argument("--env", "-e", action="append", metavar="KEY=VALUE", help="environment variable (repeatable)")
    p.add_argument("--workdir", default="/workspace", help="working directory (default /workspace)")
    p.add_argument("--log", help="output file (default /workspace/jobs/<name>-<id>.log)")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gpu", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    run = sub.add_parser("run", help="run a command on GPUs and stream its output")
    _launch_args(run)
    run.add_argument("--detach", "-d", action="store_true", help="return once the job has started")
    run.add_argument("command", nargs=argparse.REMAINDER, help="-- COMMAND [ARGS...]")
    start = sub.add_parser("start", help="start an idle job to run commands in with exec")
    _launch_args(start)
    ex = sub.add_parser("exec", help="run a command in a running job (at most 10 minutes)")
    ex.add_argument("job")
    ex.add_argument("--timeout", type=int, default=300, help="seconds (max 600)")
    ex.add_argument("command", nargs=argparse.REMAINDER)
    ls = sub.add_parser("list", help="list jobs")
    ls.add_argument("-a", "--all", action="store_true", help="include finished jobs")
    logs = sub.add_parser("logs", help="show a job's output")
    logs.add_argument("job")
    logs.add_argument("-f", "--follow", action="store_true", help="keep printing until the job ends")
    logs.add_argument("-n", "--tail", type=int, metavar="LINES", help="only the last LINES lines")
    for name, help_ in (("wait", "block until a job finishes"), ("cancel", "stop a job and release its GPUs"),
                        ("status", "show a job's details")):
        sub.add_parser(name, help=help_).add_argument("job")
    sub.add_parser("sync", help="refresh this machine's view of /workspace now")
    sub.add_parser("budget", help="time left")
    return p


def _dispatch(args) -> int:
    if args.cmd in ("run", "start"):
        command = _command(args.command) if args.cmd == "run" else []
        if args.cmd == "run" and not command:
            print("gpu: no command given (gpu run [options] -- COMMAND)", file=sys.stderr)
            return 2
        job = Job.create(*command, gpu=args.gpus, nodes=args.nodes,
                         timeout=args.time, name=args.name, image=_image(args), env=_env(args.env),
                         workdir=args.workdir, log_path=args.log)
        print(f"job {job.object_id} ({job.name}) started; output: {job.log_path}", file=sys.stderr)
        if args.cmd == "start" or args.detach:
            print(job.object_id)
            return 0
        for chunk in job.follow():
            sys.stdout.write(chunk)
            sys.stdout.flush()
        rc = job.wait()
        print(_ended(job, rc), file=sys.stderr)
        return rc if isinstance(rc, int) and 0 <= rc < 256 else 1
    if args.cmd == "exec":
        proc = Job.from_id(args.job).exec(*_command(args.command), timeout=args.timeout, stream=True)
        return proc.returncode if 0 <= proc.returncode < 256 else 1
    if args.cmd == "list":
        print(_table(Job.list(include_finished=args.all)))
        return 0
    if args.cmd == "logs":
        job = Job.from_id(args.job)
        if args.follow:
            for chunk in job.follow():
                sys.stdout.write(chunk)
                sys.stdout.flush()
        elif args.tail:
            sys.stdout.write(job.tail_lines(args.tail))
        else:
            for chunk in job.iter_logs():
                sys.stdout.write(chunk)
        return 0
    if args.cmd == "wait":
        job = Job.from_id(args.job)
        rc = job.wait()
        print(_ended(job, rc))
        return 0
    if args.cmd == "cancel":
        job = Job.from_id(args.job)
        job.terminate()
        print(f"job {job.object_id} {'STOPPING' if job.status == 'RUNNING' else job.status}")
        return 0
    if args.cmd == "status":
        print(json.dumps(Job.from_id(args.job).info(), indent=2))
        return 0
    if args.cmd == "sync":
        ok = sync()
        if ok:
            print("/workspace refreshed")
        return 0 if ok else 1
    if args.cmd == "budget":
        print(report(usage()))
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return _dispatch(args)
    except ClusterError as e:
        print(f"gpu: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
