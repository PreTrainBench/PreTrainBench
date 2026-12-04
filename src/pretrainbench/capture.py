"""Records everything Harbor runs on its Modal machines (the agent's and the verifier's) as
it happens, from the launcher's side. Nothing changes inside the machines (same commands,
environment, files and processes) and Harbor gets the same results as from its own Modal
environment, which this extends. The launcher selects it with
`-e pretrainbench.capture:CapturingModal --ek capture_dir=runs/<id>/capture`.

capture/<agent|verifier>-<Harbor's start time>-<n>.jsonl, one file per command, one JSON
record per line:
  {"kind": "exec", "t", "sandbox", "session", "command", "cwd", "timeout", "env_keys"}
  {"t", "stream": "stdout" | "stderr", "data"}   each chunk as received, stamped on arrival
  {"kind": "cancelled", "t"}   Harbor stopped waiting (e.g. the agent's time limit); reading goes on
  {"kind": "error", "t", "stream", "error"}
  {"kind": "exit", "t", "returncode"}
Secrets are replaced by [REDACTED] before anything is written, as Harbor does in its own
results (launcher_secrets). capture/sandboxes.jsonl: each machine Harbor created.

capture/agent_files.tsv: path, size, mtime and ctime of every file the agent created or
changed on its machine's own filesystem (not /workspace or other mounts), listed after the
agent ended.

Also stops the agent when it ends (stop_agent_processes), like a container killed at its
deadline: Harbor itself only stops waiting for the agent's command, which would otherwise
keep running, with anything it started, until the machine is shut down after log collection.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import time
from pathlib import Path

from harbor.environments.base import ExecResult
from harbor.environments.modal import ModalEnvironment, _cached_env_secret
from harbor.utils.env import is_sensitive_env_key

FSYNC_S = 5  # capture files are flushed per batch and synced to disk at most this often
# Numbered across all machines of this Harbor process, which is stamped in the name so a later
# one (e.g. `harbor trial regrade`) adds files rather than appending to these.
_numbers = itertools.count(1)
_STARTED = time.strftime("%Y%m%d-%H%M%S")
_agent_machines: list[CapturingModal] = []
_agent_started: float | None = None  # launcher's clock, set by RunClock when the agent starts
log = logging.getLogger(__name__)

# Every process on the machine gets TERM, then KILL if still there 30 s later, as in
# PostTrainBench (also anything started meanwhile), except PID 1, kernel threads, this shell, its parent and
# its children, and Harbor's keepalive (`sh -c "sleep infinity"`). The keepalive is matched by its
# command because its PID differs between images, and killing it shuts the machine down before
# Harbor downloads the agent's logs. Each signal is printed with the process's command line, so
# the capture file shows what was still running.
STOP_AGENT = r"""
others() {
  pids=""
  for p in /proc/[0-9]*; do
    p=${p#/proc/}; [ "$p" -gt 1 ] && [ "$p" != $$ ] && [ "$p" != "$PPID" ] || continue
    # kernel threads and zombies have no command line (a VM runtime shows ~180 kernel threads)
    [ -n "$(tr '\0' ' ' 2>/dev/null </proc/$p/cmdline)" ] || continue
    # Harbor's keepalive (sh -c "sleep infinity"): killing it shuts the whole machine down
    case "$(tr '\0' ' ' 2>/dev/null </proc/$p/cmdline)" in "sh -c sleep infinity "|"sleep infinity ") continue;; esac
    ppid=""; while read -r k v; do [ "$k" = PPid: ] && ppid=$v && break; done 2>/dev/null </proc/$p/status
    [ -n "$ppid" ] && [ "$ppid" != $$ ] && pids="$pids $p"
  done
}
signal() { others; for p in $pids; do echo "$1 $p $(tr '\0' ' ' 2>/dev/null </proc/$p/cmdline)"; kill -$1 $p 2>/dev/null; done; }
signal TERM
for i in $(seq 60); do others; [ -z "$pids" ] && break; sleep 0.5; done
for i in 1 2 3; do signal KILL; done
# Processes the kernel killed for running out of memory during the run (a VM runtime has a real
# kernel, which kills a process rather than Modal stopping the machine); counted by the launcher.
dmesg 2>/dev/null | grep -i "killed process" | sed 's/^/oom-kill: /'
true
"""

# A VM runtime's commands start with 1024 open files allowed (gVisor: 1048576); raised on its
# first process, which every later command inherits.
RAISE_NOFILE = ("prlimit --pid 1 --nofile=1048576:1048576 2>/dev/null || python3 -c 'import resource; "
                "resource.prlimit(1, resource.RLIMIT_NOFILE, (1048576, 1048576))'")


REDACTED = "[REDACTED]"


def launcher_secrets() -> set[str]:
    """What Harbor would scrub (values of sensitive variables, by its own rule) from the
    launcher's environment, which holds every login and token of the run, plus the tokens in
    Codex's auth.json, agy's sign-in and muse's login, which reach the agent's machine as files.
    Values of 8+ characters only."""
    from pretrainbench.antigravity import token_file
    from pretrainbench.muse import auth_file

    found = {v for k, v in os.environ.items() if is_sensitive_env_key(k)}
    stack = []
    for path in (Path.home() / ".codex" / "auth.json", token_file(), auth_file()):
        try:
            stack.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass
    while stack:
        for k, v in stack.pop().items():
            if isinstance(v, dict):
                stack.append(v)
            elif isinstance(v, str) and is_sensitive_env_key(k):
                found.add(v)
    return {s for s in found if len(s) >= 8}


class _Redactor:
    """Replaces secrets in one stream. A tail that may be the start of a secret split across
    chunks is held back until the next chunk, or the end."""

    def __init__(self, secrets: list[str]) -> None:
        self.secrets, self.held = secrets, ""

    def __call__(self, text: str, final: bool = False) -> str:
        text = self.held + text
        for s in self.secrets:
            text = text.replace(s, REDACTED)
        cut = len(text)
        for s in [] if final else self.secrets:
            i = text.find(s[0], max(0, len(text) - len(s) + 1))
            while i != -1 and not s.startswith(text[i:]):
                i = text.find(s[0], i + 1)
            if i != -1:
                cut = min(cut, i)
        self.held = text[cut:]
        return text[:cut]


def _append(path: Path, records: list[dict], sync: bool) -> None:
    with open(path, "a") as f:
        f.write("".join(json.dumps(r) + "\n" for r in records))
        f.flush()
        if sync:
            os.fsync(f.fileno())


class _Recorder:
    """One command's capture file. Records are queued and written by a separate task (the
    redaction, encoding and disk writes in a worker thread), so reading the output is never
    held up. Each file ends with an exit, cancelled or error record (see CapturingModal.stop)."""

    def __init__(self, path: Path, header: dict, secrets: set[str]) -> None:
        self.path = path
        self.secrets = sorted(secrets, key=len, reverse=True)
        self.streams = {name: _Redactor(self.secrets) for name in ("stdout", "stderr")}
        self.queue: asyncio.Queue = asyncio.Queue()
        self.task = asyncio.create_task(self._write())
        self.put(header)

    def put(self, record: dict) -> None:
        record = {"t": time.time()} | record
        if self.task.done():  # the writer was cancelled (shutdown): write directly
            self._save([record], True)
        else:
            self.queue.put_nowait(record)

    def close(self) -> None:
        self.put({"kind": "end"})  # not written; flushes what redaction held back and stops the writer

    def _save(self, batch: list[dict], sync: bool) -> None:
        out = []
        for r in batch:
            if "data" in r:
                r = r | {"data": self.streams[r["stream"]](r["data"])}
                if not r["data"]:
                    continue
            else:
                if r.get("kind") in ("exit", "end"):  # the streams have ended: release what was held back
                    out += [{"t": r["t"], "stream": name, "data": rest} for name, red in self.streams.items()
                            if (rest := red("", final=True))]
                if r.get("kind") == "end":
                    continue
                r = json.loads(self._scrub(json.dumps(r)))  # e.g. a command line or an error message
            out.append(r)
        _append(self.path, out, sync)

    def _scrub(self, text: str) -> str:
        for s in self.secrets:
            text = text.replace(s, REDACTED)
        return text

    async def _write(self) -> None:
        synced = time.monotonic()
        try:
            while True:
                batch = [await self.queue.get()]
                while not self.queue.empty():
                    batch.append(self.queue.get_nowait())
                done = batch[-1].get("kind") == "end"  # close() is always the last record
                sync = done or time.monotonic() - synced > FSYNC_S
                await asyncio.to_thread(self._save, batch, sync)
                if sync:
                    synced = time.monotonic()
                if done:
                    return
        except asyncio.CancelledError:  # the event loop is shutting down: write what is queued first
            batch = []
            while not self.queue.empty():
                batch.append(self.queue.get_nowait())
            self._save(batch, True)
            raise

    async def pump(self, stream, name: str) -> str:
        """Read a stream to its end, recording each chunk; returns what read() would."""
        parts = []
        try:
            async for chunk in stream:
                self.put({"stream": name, "data": chunk})
                parts.append(chunk)
        except BaseException as exc:
            self.put({"kind": "error", "stream": name, "error": f"{type(exc).__name__}: {exc}"})
            raise
        return "".join(parts)


class CapturingModal(ModalEnvironment):
    def __init__(self, *args, capture_dir: str, agent_runtime: str = "gvisor", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._capture_dir = Path(capture_dir)
        self._capture_dir.mkdir(parents=True, exist_ok=True)
        self._role = "agent" if self.session_id.endswith("__env") else "verifier"
        # `--ek agent_runtime=vm`: the agent's (CPU-only) machine runs as a VM with its own Linux
        # kernel, whose OOM killer kills a process instead of Modal killing the whole machine. The
        # verifier needs a GPU, which only gVisor supports, so it keeps the default.
        if self._role == "agent" and agent_runtime == "vm":
            self._vm_runtime_enabled = True  # Harbor's switch for experimental_options={"vm_runtime": True}
        self._redact_values = launcher_secrets()  # not _secrets: Harbor uses that for Modal secret names
        self._writers: set[asyncio.Task] = set()
        self._draining: set[asyncio.Task] = set()  # commands Harbor stopped waiting for, still recorded
        if self._role == "agent":
            _agent_machines.append(self)

    async def _create_sandbox(self, **kwargs):
        sandbox = await super()._create_sandbox(**kwargs)
        if getattr(self, "_vm_runtime_enabled", False):
            raise_limit = await sandbox.exec.aio("sh", "-c", RAISE_NOFILE)
            await raise_limit.wait.aio()
        kernel = None
        if self._role == "agent":  # which runtime it really got: gVisor's kernel says "gvisor"
            uname = await sandbox.exec.aio("uname", "-r")
            kernel = (await uname.stdout.read.aio()).strip()
            await uname.wait.aio()
        _append(self._capture_dir / "sandboxes.jsonl", [{
            "t": time.time(), "sandbox": sandbox.object_id, "session": self.session_id, "role": self._role,
            "kernel": kernel}], True)
        return sandbox

    async def stop(self, delete: bool):
        try:
            return await super().stop(delete)
        finally:
            await self.flush_captures()

    async def flush_captures(self, timeout: float = 60) -> None:
        """Wait (bounded) for the commands still being recorded, which end once the machine has
        stopped, then for every capture file to be written to its last record."""
        if self._draining:
            _, late = await asyncio.wait(self._draining, timeout=timeout)
            for task in late:
                task.cancel()  # _drain records that the capture was cut short
            await asyncio.gather(*late, return_exceptions=True)
        await asyncio.gather(*self._writers, return_exceptions=True)

    async def _sdk_exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                        timeout_sec: int | None = None, shell: str = "bash", login: bool = False) -> ExecResult:
        """ModalEnvironment._sdk_exec (same call, same result, same errors), with stdout and
        stderr read chunk by chunk, both at once, instead of each in one piece."""
        env = self._merge_env(env)
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        try:
            process = await self._sandbox.exec.aio(
                shell, "-lc" if login else "-c", command, workdir=cwd,
                secrets=[_cached_env_secret(env)] if env else [], timeout=timeout_sec)
        except Exception as exc:
            await self._raise_if_unexpected_exit_137(cause=exc)
            raise

        rec = _Recorder(self._capture_dir / f"{self._role}-{_STARTED}-{next(_numbers):05d}.jsonl", {
            "kind": "exec", "sandbox": self._sandbox.object_id, "session": self.session_id, "command": command,
            "cwd": cwd, "timeout": timeout_sec, "env_keys": sorted(env or {})},
            self._redact_values | {v for k, v in (env or {}).items() if is_sensitive_env_key(k) and len(v) >= 8})
        self._keep(self._writers, rec.task)
        out = asyncio.create_task(rec.pump(process.stdout, "stdout"))
        err = asyncio.create_task(rec.pump(process.stderr, "stderr"))
        try:
            # Shielded: if Harbor cancels this call, the reads go on (see _drain).
            stdout = await asyncio.shield(out)
            stderr = await asyncio.shield(err)
            return_code = await process.wait.aio()
        except asyncio.CancelledError:
            rec.put({"kind": "cancelled"})
            self._keep(self._draining, asyncio.create_task(self._drain(rec, process, out, err)))
            raise
        except Exception as exc:
            self._keep(self._draining, asyncio.create_task(self._drain(rec, process, out, err)))
            await self._raise_if_unexpected_exit_137(cause=exc)
            raise
        rec.put({"kind": "exit", "returncode": return_code})
        rec.close()
        return ExecResult(stdout=stdout, stderr=stderr, return_code=return_code)

    async def _drain(self, rec: _Recorder, process, *reads: asyncio.Task) -> None:
        """Keep recording a command Harbor no longer waits for, until its output ends (it
        exits, or its machine stops)."""
        try:
            await asyncio.gather(*reads, return_exceptions=True)
            rec.put({"kind": "exit", "returncode": await process.wait.aio()})
        except asyncio.CancelledError:
            rec.put({"kind": "error", "stream": None, "error": "capture stopped before the command ended"})
            raise
        except Exception as exc:  # noqa: BLE001
            rec.put({"kind": "error", "stream": None, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            rec.close()

    @staticmethod
    def _keep(tasks: set[asyncio.Task], task: asyncio.Task) -> None:
        tasks.add(task)
        task.add_done_callback(tasks.discard)


class RescoreModal(CapturingModal):
    """CapturingModal for `harbor trial regrade`, which has no way to pass environment
    kwargs: they come from the environment variable pretrainbench.rescore sets (JSON with
    capture_dir, volumes, labels and sandbox_timeout_secs), so the verifier gets the run's
    volume with the checkpoint on it."""

    def __init__(self, *args, **kwargs) -> None:
        extra = json.loads(os.environ.get("PRETRAINBENCH_ENV_KWARGS") or "{}")
        super().__init__(*args, **(kwargs | extra))


def agent_started() -> None:
    global _agent_started
    _agent_started = time.time()


async def stop_agent_processes() -> None:
    """Stop everything still running on the agent's machine (see STOP_AGENT), keeping the
    machine itself for Harbor's log download and collection, then list the files the agent
    changed there. Called when the agent ends, before any of that (RunClock); both commands
    and their output are in the capture files."""
    for machine in _agent_machines:
        if machine._sandbox is None:
            continue
        try:
            await machine._sdk_exec(STOP_AGENT, timeout_sec=120)
            if _agent_started is not None:
                # -xdev: the machine's own filesystem only (not /proc, /sys, /dev, /workspace or other
                # mounts); a few seconds' margin between the launcher's clock and the machine's. The
                # change time also catches files whose modification time was kept (tar, cp -p).
                since = int(_agent_started) - 5
                listing = await machine._sdk_exec(
                    f"find / -xdev \\( -newermt @{since} -o -newerct @{since} \\) ! -type d "
                    "-printf '%p\\t%s\\t%T@\\t%C@\\n' 2>/dev/null; true", timeout_sec=600)
                (machine._capture_dir / "agent_files.tsv").write_text("path\tbytes\tmtime\tctime\n" + listing.stdout)
        except Exception as exc:  # noqa: BLE001 - log collection goes ahead regardless
            log.warning("could not stop the agent's processes on %s: %s", machine.session_id, exc)


# What a finished run should have left in runs/<id>/ (globs), checked by the launcher.
TRIAL = "harbor/*/*/"
EXPECTED = {
    "gateway_report": "gateway_report.json",
    "gateway_events": "gateway_events.jsonl",
    "agent_capture": "capture/agent-*.jsonl",
    "verifier_capture": "capture/verifier-*.jsonl",
    "agent_files": "capture/agent_files.tsv",
    "judge_verdict": TRIAL + "verifier/judge.json",
    "judge_stream": TRIAL + "verifier/judge_stream.jsonl",
    "judge_sessions": TRIAL + "verifier/judge_sessions/**/*.jsonl",
    "test_metrics": TRIAL + "verifier/test_metrics.json",
    "reward": TRIAL + "verifier/reward.json",
    "summary": TRIAL + "verifier/summary.json",
}
# The harness's own record, where Harbor's agent wrappers leave it: output and session files.
HARNESS_OUTPUT = {"codex": "codex.txt", "claude-code": "claude-code.txt", "antigravity-cli": "antigravity-stream.jsonl",
                  "muse-code": "muse-code.jsonl", "zcode": "zcode.jsonl"}
HARNESS_SESSIONS = {"antigravity-cli": "antigravity-cli.trajectory.jsonl", "muse-code": "sessions/**/session.jsonl",
                    "zcode": "zcode/cli/rollout/*.jsonl"}
NO_TRAJECTORY = {"muse-code", "zcode"}  # Harbor's muse agent writes no ATIF trajectory.json, nor does our zcode one


def completeness(run_dir: Path, harness: str) -> dict:
    """Which of the run's records exist, written to runs/<id>/completeness.json."""
    expected = dict(EXPECTED)
    if harness in HARNESS_OUTPUT:
        expected |= {"agent_output": TRIAL + "agent/" + HARNESS_OUTPUT[harness],
                     "agent_sessions": TRIAL + "agent/" + HARNESS_SESSIONS.get(harness, "sessions/**/*.jsonl")}
        if harness not in NO_TRAJECTORY:
            expected["agent_trajectory"] = TRIAL + "agent/trajectory.json"
    files = {}
    for name, pattern in expected.items():
        found = [p for p in run_dir.glob(pattern) if p.is_file()]
        files[name] = {"present": bool(found), "files": len(found), "bytes": sum(p.stat().st_size for p in found)}
    report = {"files": files, "missing": sorted(n for n, f in files.items() if not f["present"])}
    (run_dir / "completeness.json").write_text(json.dumps(report, indent=2))
    return report
