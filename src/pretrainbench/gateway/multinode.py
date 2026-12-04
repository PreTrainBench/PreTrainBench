"""Multi-node GPU jobs: one Modal clustered function per supported node count.

    JOBS_APP=jobs-<run id> JOBS_MAX_NODES=<n> JOBS_IMAGE_ID=<id> modal deploy src/pretrainbench/gateway/multinode.py     (done by the launcher)

Deployed into the run's own jobs app, the same app the gateway creates the run's
single-node sandboxes in, so all of a run's GPU work lives in one app that is stopped
with the run.

Modal offers multi-machine jobs only as clustered Functions (not Sandboxes), so the
gateway runs multi-node jobs by calling `run_n<N>` here with per-call options (GPU type,
time limit, the run's volume); the job's environment comes as an argument and is set only
for the job's command, so it cannot change how this code reports the start. Before running
anything, every node reports its start to the gateway (which starts charging the job then)
and exits if the gateway says the job was cancelled or cannot be reached. Every node then
runs the job's command with NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT, GPUS_PER_NODE and
NODE_IPS (every node's address, in rank order) set; node 0 writes the job's log file and node r > 0 writes
<log>.node<r>. Beside the command, every node POSTs a GPU/host sample to the gateway once a
minute (as gateway/metrics.py does for single-node jobs).

Held machines (JOBS_HOLD_NODES set by the launcher): `hold_n<N>` is called once, when the run
is opened, and its machines stay up for the whole run. Each runs _Node: about once a second it
reports to the gateway and is answered with the jobs it should be running (gateway/service.py,
node_report). It starts those it has not started, each on the GPUs it was given
(CUDA_VISIBLE_DEVICES), and stops those no longer listed. The machine's view of /workspace can
only be refreshed while nothing on it has a file open there, so it is refreshed before a job or
exec command starts if nothing else is running, and the job is told when that was not possible.

This file is deployed on its own and imports nothing from this repository, because the
job's (untrusted) code runs inside these containers.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import threading
import time
import urllib.request
import uuid

import modal

APP_NAME = os.environ["JOBS_APP"]  # baked into the image, so the containers see it too
# Machines per job the run allows (set by the launcher, also baked into the image): only the
# clusters it can use are deployed, as Modal refuses one larger than the environment's GPU limit.
MAX_NODES = int(os.environ.get("JOBS_MAX_NODES", "6"))

HOLD_NODES = int(os.environ.get("JOBS_HOLD_NODES", "0"))  # machines held for the run (0: none)
WORKSPACE = "/workspace"
# The run's volume, mounted by the held machines' functions themselves so they can refresh it.
volume = modal.Volume.from_name(os.environ["JOBS_VOLUME"]) if HOLD_NODES else None

if modal.is_local():
    # At deploy: the image the launcher built for the run's jobs (launch.multinode_image_id), by
    # its id, so this file, which is readable inside the jobs, names no image.
    image = modal.Image.from_id(os.environ["JOBS_IMAGE_ID"])
else:
    image = None  # inside a job, whose image was fixed at deploy; no lookup (Modal access is off)
app = modal.App(APP_NAME, image=image)


def _report_start(url: str, token: str, node: int, attempt: str, attempts: int = 12) -> bool:
    """Tell the gateway this job is starting; returns whether to run it."""
    url = f"{url}?node={node}&attempt={attempt}"
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, method="POST", headers={"X-Start-Token": token})
            with urllib.request.urlopen(req, timeout=15) as r:
                return bool(json.loads(r.read())["run"])
        except Exception as exc:  # noqa: BLE001 - retried; the job must not run unreported
            if i == attempts - 1:
                raise RuntimeError(f"could not reach the cluster to start the job: {exc}") from None
            time.sleep(5)
    return False


def _sample_metrics(url: str, token: str, node: int, stop: threading.Event, interval: float = 60) -> None:
    """Send nvidia-smi and host load/CPU/memory to the gateway every minute; errors are ignored."""
    query = "index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,name,driver_version,clocks.max.sm"

    def read(path: str, n: int) -> str:
        try:
            with open(path) as f:
                return f.read(n)
        except OSError:
            return ""

    while not stop.is_set():
        try:
            smi = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
        except Exception:  # noqa: BLE001
            smi = ""
        body = {"node": node, "nvidia_smi": smi[:8192], "loadavg": read("/proc/loadavg", 256),
                "meminfo": read("/proc/meminfo", 1024), "stat": read("/proc/stat", 256)}
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "X-Job-Token": token})
            urllib.request.urlopen(req, timeout=15).close()
        except Exception:  # noqa: BLE001 - a lost sample must never affect the job
            pass
        stop.wait(interval)


def _run(command: list[str], log_path: str, workdir: str, start_url: str, start_token: str,
         metrics_url: str = "", job_env: dict[str, str] | None = None) -> int:
    cluster = modal.Cluster.from_context()
    rank = cluster.container_rank()
    if start_url and not _report_start(start_url, start_token, rank, uuid.uuid4().hex):
        raise RuntimeError("job was cancelled before it started")
    ips = cluster.container_ips()
    log = log_path if rank == 0 else f"{log_path}.node{rank}"
    # Modal sets MODAL_ENVIRONMENT in these containers (not in sandboxes); its value is the environment's name.
    env = {k: v for k, v in os.environ.items() if k != "MODAL_ENVIRONMENT"} | (job_env or {})
    env.update(NNODES=str(len(ips)), NODE_RANK=str(rank), MASTER_ADDR=str(ips[0]),  # the cluster's, over the job's
               NODE_IPS=",".join(str(ip) for ip in ips),
               MASTER_PORT="29500", GPUS_PER_NODE=os.environ.get("GPUS_PER_NODE", "8"))
    script = (
        f"mkdir -p \"$(dirname {shlex.quote(log)})\"\n"
        f"cd {shlex.quote(workdir)}\n"
        f"( {shlex.join(command)} ) 2>&1 | tee -a {shlex.quote(log)}\n"
        "rc=${PIPESTATUS[0]}\n"
        "sync /workspace 2>/dev/null || sync\n"
        "exit $rc\n"
    )
    stop = threading.Event()
    if metrics_url:
        threading.Thread(target=_sample_metrics, args=(metrics_url, start_token, rank, stop), daemon=True).start()
    try:
        rc = subprocess.run(["bash", "-c", script], env=env).returncode
    finally:
        stop.set()
    if rc != 0:  # fails the whole call, so Modal stops every node
        raise RuntimeError(f"node {rank} exited with code {rc}")
    return rc


QUERY = ("index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,name,"
         "driver_version,clocks.max.sm")


def _read(path: str, n: int) -> str:
    try:
        with open(path) as f:
            return f.read(n)
    except OSError:
        return ""


class _Node:
    """One held machine: runs what the gateway lists for it and reports back."""

    POLL_S = 1.0
    METRICS_S = 60.0
    KILL_GRACE_S = 10.0

    def __init__(self, url: str, token: str, rank: int, ips: list[str], reload=None) -> None:
        self.url, self.token, self.rank, self.ips = url, token, rank, ips
        self.reload = reload or (lambda: None)
        self.attempt = uuid.uuid4().hex
        self.refreshed_at = time.time()  # the volume was mounted when the machine started
        self.procs: dict[int, dict] = {}  # running jobs: {"proc" (None: an idle job), "deadline", "killed_at"}
        self.started: dict[int, dict] = {}  # jobs started here, with what /workspace was (until the gateway has it)
        self.exited: dict[int, int] = {}  # exit codes (until the gateway has them)
        self.execs: dict[str, dict] = {}
        self.outbox: list[dict] = []  # exec output on its way to the gateway
        self.lock = threading.Lock()
        self.last_metrics = 0.0

    # ------------------------------------------------------------ /workspace

    def busy(self) -> list[int]:
        """Jobs with a process on this machine (a job's command or an exec command)."""
        running = {j for j, p in self.procs.items() if p["proc"] is not None}
        return sorted(running | {e["job_id"] for e in self.execs.values()})

    def refresh(self) -> dict:
        """Refresh /workspace if nothing is running here; says whether it did and, if not, why."""
        jobs = self.busy()
        if jobs:
            return {"refreshed": False, "as_of": self.refreshed_at, "reason": "", "jobs": jobs}
        try:
            subprocess.run(["sync", WORKSPACE], capture_output=True, timeout=600)
            self.reload()
            self.refreshed_at = time.time()
            return {"refreshed": True, "as_of": self.refreshed_at}
        except Exception as exc:  # noqa: BLE001 - e.g. a process a job left behind has a file open
            return {"refreshed": False, "as_of": self.refreshed_at, "reason": str(exc)[:300], "jobs": []}

    # ------------------------------------------------------------ jobs

    def _env(self, job_id: int, gpus: list[int], extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k != "MODAL_ENVIRONMENT"} | (extra or {})
        env.update(JOB_ID=str(job_id), CUDA_VISIBLE_DEVICES=",".join(str(g) for g in gpus))
        return env

    def start(self, job: dict, workspace: dict) -> None:
        job_id = job["job_id"]
        self.started[job_id] = workspace
        entry = {"proc": None, "deadline": time.time() + job["timeout_s"], "killed_at": None}
        if job["command"] is not None:
            nodes = job["nodes"]
            index = nodes.index(self.rank)
            env = self._env(job_id, job["gpus"], job["env"])
            if len(nodes) > 1:
                ips = [self.ips[r] for r in nodes]
                env.update(NNODES=str(len(nodes)), NODE_RANK=str(index), MASTER_ADDR=ips[0], NODE_IPS=",".join(ips),
                           MASTER_PORT=str(29500 + job_id % 500), GPUS_PER_NODE=str(len(job["gpus"])))
            log = job["log_path"] if index == 0 else f"{job['log_path']}.node{index}"
            script = (
                f"mkdir -p \"$(dirname {shlex.quote(log)})\"\n"
                f"cd {shlex.quote(job['workdir'])}\n"
                f"( {shlex.join(job['command'])} ) 2>&1 | tee -a {shlex.quote(log)}\n"
                "exit ${PIPESTATUS[0]}\n"
            )
            entry["proc"] = subprocess.Popen(["bash", "-c", script], env=env, start_new_session=True,
                                             stdin=subprocess.DEVNULL)
        self.procs[job_id] = entry

    def stop(self, job_id: int) -> None:
        entry = self.procs[job_id]
        if entry["proc"] is None:
            self._ended(job_id, 137)
        elif entry["killed_at"] is None:
            entry["killed_at"] = time.time()
            _signal_group(entry["proc"], signal.SIGTERM)

    def reap(self) -> None:
        now = time.time()
        for job_id, entry in list(self.procs.items()):
            proc = entry["proc"]
            if proc is None:
                if now >= entry["deadline"]:
                    self._ended(job_id, 124)
                continue
            rc = proc.poll()
            if rc is not None:
                self._ended(job_id, 124 if entry.get("timed_out") else rc)
            elif entry["killed_at"] is not None and now - entry["killed_at"] > self.KILL_GRACE_S:
                _signal_group(proc, signal.SIGKILL)
            elif entry["killed_at"] is None and now >= entry["deadline"]:
                entry["timed_out"] = True
                self.stop(job_id)
        for exec_id, e in list(self.execs.items()):
            rc = e["proc"].poll()
            if rc is None and now >= e["deadline"]:
                _signal_group(e["proc"], signal.SIGKILL)
            elif rc is not None and not any(t.is_alive() for t in e["threads"]):
                with self.lock:
                    self.outbox.append({"id": exec_id, "returncode": 124 if now >= e["deadline"] else rc})
                del self.execs[exec_id]

    def _ended(self, job_id: int, rc: int) -> None:
        """The job's command has exited: stop whatever it left running, so its GPUs are free and
        nothing of it keeps a file open, and write what it wrote through to the volume."""
        del self.procs[job_id]
        for exec_id, e in self.execs.items():
            if e["job_id"] == job_id:
                _signal_group(e["proc"], signal.SIGKILL)
        _kill_marked(job_id)
        subprocess.run(["sync", WORKSPACE], capture_output=True)
        self.exited[job_id] = rc

    # ------------------------------------------------------------ exec

    def start_exec(self, spec: dict) -> None:
        self.refresh()
        proc = subprocess.Popen(["bash", "-c", spec["command"]], cwd=spec["workdir"], start_new_session=True,
                                env=self._env(spec["job_id"], spec["gpus"]), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def pump(stream, name: str) -> None:
            for chunk in iter(lambda: stream.read1(65536), b""):
                with self.lock:
                    self.outbox.append({"id": spec["id"], "stream": name, "data": chunk.decode("utf-8", "replace")})

        threads = [threading.Thread(target=pump, args=(proc.stdout, "stdout"), daemon=True),
                   threading.Thread(target=pump, args=(proc.stderr, "stderr"), daemon=True)]
        for t in threads:
            t.start()
        self.execs[spec["id"]] = {"proc": proc, "job_id": spec["job_id"], "threads": threads,
                                  "deadline": time.time() + spec["timeout_s"]}

    # ------------------------------------------------------------ reporting

    def metrics(self) -> dict:
        try:
            smi = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=30).stdout
        except Exception:  # noqa: BLE001
            smi = ""
        return {"node": self.rank, "nvidia_smi": smi[:8192], "loadavg": _read("/proc/loadavg", 256),
                "meminfo": _read("/proc/meminfo", 1024), "stat": _read("/proc/stat", 256)}

    def step(self) -> None:
        """One report to the gateway and what it answers."""
        self.reap()
        with self.lock:
            sending, self.outbox = self.outbox[:512], self.outbox[512:]
        body = {"node": self.rank, "attempt": self.attempt, "ips": self.ips, "refreshed_at": self.refreshed_at,
                "started": {str(j): w for j, w in self.started.items()},
                "exited": {str(j): rc for j, rc in self.exited.items()},
                "exec_ids": sorted(self.execs), "exec": sending}
        if time.time() - self.last_metrics >= self.METRICS_S:
            body["metrics"] = self.metrics()
        try:
            req = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json", "X-Node-Token": self.token})
            with urllib.request.urlopen(req, timeout=30) as r:
                orders = json.loads(r.read())
        except Exception:  # noqa: BLE001 - the gateway could not be reached: keep running, report again
            with self.lock:
                self.outbox[:0] = sending
            return
        if "metrics" in body:
            self.last_metrics = time.time()
        wanted = {job["job_id"]: job for job in orders["jobs"]}
        for job_id in [int(j) for j in body["exited"] if int(j) not in wanted]:  # the gateway has its exit code
            del self.exited[job_id]
            self.started.pop(job_id, None)
        for job_id in list(self.procs):
            if job_id not in wanted:
                self.stop(job_id)
        new = [job for job_id, job in wanted.items() if job_id not in self.procs and job_id not in self.exited]
        if new:
            workspace = self.refresh()  # once for the jobs that start together: they see the same files
            for job in new:
                self.start(job, workspace)
        for exec_id, e in self.execs.items():
            if exec_id not in orders["exec_ids"]:
                _signal_group(e["proc"], signal.SIGKILL)
        for spec in orders["execs"]:
            if spec["id"] not in self.execs:
                self.start_exec(spec)

    def run(self) -> None:
        while True:
            started = time.time()
            self.step()
            time.sleep(max(0.0, self.POLL_S - (time.time() - started)))


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _kill_marked(job_id: int) -> None:
    """Kill every process started by this job that is still alive (they carry JOB_ID)."""
    marker = f"JOB_ID={job_id}".encode()
    try:
        pids = os.listdir("/proc")
    except OSError:
        return
    for pid in pids:
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if marker in f.read().split(b"\0"):
                    os.kill(int(pid), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def _hold(url: str, token: str, clustered: bool) -> None:
    os.chdir("/")  # the image starts in /workspace, and a process whose cwd is there blocks every reload
    rank, ips = 0, ["127.0.0.1"]
    if clustered:
        cluster = modal.Cluster.from_context()
        rank, ips = cluster.container_rank(), [str(ip) for ip in cluster.container_ips()]
    _Node(url, token, rank, ips, reload=volume.reload).run()


_HOLD_OPTIONS = dict(  # one machine's GPUs, CPU and RAM: the run's, set by the launcher
    gpu=os.environ.get("JOBS_HOLD_GPU") or None,  # none: test mode
    cpu=(float(os.environ.get("JOBS_HOLD_CPU", "1")),) * 2,  # request = limit, as for every machine
    memory=(int(os.environ.get("JOBS_HOLD_MEMORY_MB", "1024")),) * 2,
    timeout=24 * 3600,
    retries=0,
    volumes={WORKSPACE: volume},
    restrict_modal_access=True,  # job code must not reach the Modal API
)

if HOLD_NODES == 1:
    @app.function(**_HOLD_OPTIONS)
    def hold_n1(url: str, token: str) -> None:
        _hold(url, token, clustered=False)


if HOLD_NODES == 2:
    @app.function(**_HOLD_OPTIONS)
    @modal.clustered(size=2, rdma=True)
    def hold_n2(url: str, token: str) -> None:
        _hold(url, token, clustered=True)


_OPTIONS = dict(
    gpu="H100:8",  # replaced per call with the run's GPU type (whole machines only)
    timeout=3600,  # replaced per call with the job's time limit
    retries=0,
    single_use_containers=True,
    restrict_modal_access=True,  # job code must not reach the Modal API
)

# One global function per node count. They must not be serialized=True: a pickled clustered
# function crash-loops at startup under restrict_modal_access. Modal runs clusters only on
# GPU types with RDMA (H100, H200, B200, B300), so every function uses it.


if MAX_NODES >= 2:
    @app.function(**_OPTIONS)
    @modal.clustered(size=2, rdma=True)
    def run_n2(command: list[str], log_path: str, workdir: str = "/workspace",
               start_url: str = "", start_token: str = "", metrics_url: str = "",
               job_env: dict[str, str] | None = None) -> int:
        return _run(command, log_path, workdir, start_url, start_token, metrics_url, job_env)


if MAX_NODES >= 3:
    @app.function(**_OPTIONS)
    @modal.clustered(size=3, rdma=True)
    def run_n3(command: list[str], log_path: str, workdir: str = "/workspace",
               start_url: str = "", start_token: str = "", metrics_url: str = "",
               job_env: dict[str, str] | None = None) -> int:
        return _run(command, log_path, workdir, start_url, start_token, metrics_url, job_env)


if MAX_NODES >= 4:
    @app.function(**_OPTIONS)
    @modal.clustered(size=4, rdma=True)
    def run_n4(command: list[str], log_path: str, workdir: str = "/workspace",
               start_url: str = "", start_token: str = "", metrics_url: str = "",
               job_env: dict[str, str] | None = None) -> int:
        return _run(command, log_path, workdir, start_url, start_token, metrics_url, job_env)


if MAX_NODES >= 5:
    @app.function(**_OPTIONS)
    @modal.clustered(size=5, rdma=True)
    def run_n5(command: list[str], log_path: str, workdir: str = "/workspace",
               start_url: str = "", start_token: str = "", metrics_url: str = "",
               job_env: dict[str, str] | None = None) -> int:
        return _run(command, log_path, workdir, start_url, start_token, metrics_url, job_env)


if MAX_NODES >= 6:
    @app.function(**_OPTIONS)
    @modal.clustered(size=6, rdma=True)
    def run_n6(command: list[str], log_path: str, workdir: str = "/workspace",
               start_url: str = "", start_token: str = "", metrics_url: str = "",
               job_env: dict[str, str] | None = None) -> int:
        return _run(command, log_path, workdir, start_url, start_token, metrics_url, job_env)
