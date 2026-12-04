"""Python API for the GPU cluster.

    import cluster

    sb = cluster.Job.create("torchrun", "--nproc_per_node=8", "train.py",
                                gpu=8, timeout=4 * 3600, name="train")
    print(sb.logs())          # output so far (also written to sb.log_path on /workspace)
    sb.wait()                 # block until it finishes; returns the exit code
    cluster.usage()           # GPUs in use and time remaining

Each job runs on a GPU machine with the requested GPUs and the shared /workspace
mounted. It runs the given command and stops when the command exits, when its
time limit (`timeout`, seconds) is reached, or when you call terminate(). With no command
it stays up until terminated or timed out, and you can run commands in it with exec().
"""

from __future__ import annotations

import re
import sys
import time
import uuid
from typing import Iterator

from cluster._http import ClusterError, client, sync_workspace

__all__ = ["ClusterError", "ContainerProcess", "Image", "Job", "Usage", "sync", "usage"]

_TERMINAL = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "DEADLINE", "ERROR"}


def parse_duration(value: int | float | str) -> int:
    """Seconds from an int, or strings like '90', '45m', '4h', '1h30m', 'HH:MM:SS'."""
    if isinstance(value, (int, float)):
        return int(value)
    s = value.strip().lower()
    if s.isdigit():
        return int(s)
    if ":" in s:
        parts = [int(p) for p in s.split(":")]
        while len(parts) < 3:
            parts.insert(0, 0)
        h, m, sec = parts
        return h * 3600 + m * 60 + sec
    total, matched = 0, False
    for num, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([dhms])", s):
        total += float(num) * {"d": 86400, "h": 3600, "m": 60, "s": 1}[unit]
        matched = True
    if not matched:
        raise ValueError(f"cannot parse duration {value!r}")
    return int(total)


class Image:
    """Packages and commands to install on a job's machine before its command runs."""

    def __init__(self, apt=(), pip=(), commands=()) -> None:
        self._apt, self._pip, self._commands = tuple(apt), tuple(pip), tuple(commands)

    def pip_install(self, *packages: str) -> "Image":
        return Image(self._apt, self._pip + packages, self._commands)

    def apt_install(self, *packages: str) -> "Image":
        return Image(self._apt + packages, self._pip, self._commands)

    def run_commands(self, *commands: str) -> "Image":
        return Image(self._apt, self._pip, self._commands + commands)

    def _spec(self) -> dict:
        return {"apt": list(self._apt), "pip": list(self._pip), "commands": list(self._commands)}

    def __repr__(self) -> str:
        return f"Image({self._spec()})"


class _Text:
    def __init__(self, text: str) -> None:
        self._text = text

    def read(self) -> str:
        return self._text


class ContainerProcess:
    """Result of Job.exec(): .returncode, .stdout.read(), .stderr.read()."""

    def __init__(self, stdout: str, stderr: str, returncode: int) -> None:
        self.stdout, self.stderr, self.returncode = _Text(stdout), _Text(stderr), returncode

    def wait(self) -> int:
        return self.returncode

    def __repr__(self) -> str:
        return f"ContainerProcess(returncode={self.returncode})"


class Job:
    def __init__(self, info: dict) -> None:
        self._info = info

    # ----------------------------------------------------------- construction

    @classmethod
    def create(
        cls,
        *args: str,
        gpu: int = 1,
        timeout: int | str = 3600,
        nodes: int = 1,
        name: str | None = None,
        image: Image | None = None,
        env: dict[str, str] | None = None,
        workdir: str = "/workspace",
        log_path: str | None = None,
        wait_until_running: bool = True,
    ) -> "Job":
        """Start a job with `gpu` GPUs (on each of `nodes` machines) that runs `args` (or idles,
        if no args) for at most `timeout` seconds."""
        sync_workspace()
        body = {
            "gpus": int(gpu),
            "nodes": int(nodes),
            "timeout_s": parse_duration(timeout),
            "command": [str(a) for a in args] or None,
            "name": name,
            "image": (image or Image())._spec(),
            "env": env or {},
            "workdir": workdir,
            "log_path": log_path,
            "request_id": uuid.uuid4().hex,
        }
        resp = client().call("POST", "/v1/jobs", body)
        if resp.get("note"):
            print(f"note: {resp['note']}", file=sys.stderr)
        sb = cls(resp["job"])
        if wait_until_running:
            sb._wait_until_started()
            if sb._info.get("note"):  # e.g. its machine could not refresh /workspace
                print(f"note: {sb._info['note']}", file=sys.stderr)
        return sb

    @classmethod
    def from_id(cls, job_id: int | str) -> "Job":
        return cls(client().call("GET", f"/v1/jobs/{job_id}"))

    get = from_id

    @classmethod
    def from_name(cls, name: str) -> "Job":
        """The most recent job with this name."""
        return cls.from_id(name)

    @classmethod
    def list(cls, include_finished: bool = False) -> list["Job"]:
        jobs = client().call("GET", "/v1/jobs", query={"all": str(include_finished).lower()})["jobs"]
        return [cls(j) for j in jobs]

    # ----------------------------------------------------------- state

    @property
    def object_id(self) -> int:
        return self._info["job_id"]

    job_id = object_id
    id = object_id

    @property
    def name(self) -> str:
        return self._info["name"]

    @property
    def status(self) -> str:
        return self._info["status"]

    @property
    def log_path(self) -> str:
        return self._info["log_path"]

    @property
    def returncode(self) -> int | None:
        return self._info["returncode"]

    def info(self) -> dict:
        return dict(self._info)

    def refresh(self) -> "Job":
        self._info = client().call("GET", f"/v1/jobs/{self.object_id}")
        return self

    def _wait_until_started(self, note_every_s: float = 5 * 60) -> None:
        """Wait, however long it takes, for the job's machines; say so every few minutes."""
        start = last_note = time.time()
        while self.status == "PENDING":
            time.sleep(2)
            self.refresh()
            if time.time() - last_note >= note_every_s:
                last_note = time.time()
                print(f"job {self.object_id} is still waiting for machines ({(last_note - start) / 60:.0f} min); "
                      "Ctrl-C stops waiting, the job stays queued (gpu cancel to drop it)", file=sys.stderr)
        if self.status == "ERROR":
            raise ClusterError(f"job {self.object_id} failed to start: {self._info.get('error')}")

    def poll(self) -> int | None:
        """Exit code if finished, else None."""
        self.refresh()
        return self.returncode if self.status in _TERMINAL else None

    def wait(self, timeout: float | None = None) -> int | None:
        """Block until the job finishes (or `timeout` seconds pass); returns the exit code."""
        end = None if timeout is None else time.time() + timeout
        while self.status not in _TERMINAL:
            remaining = 55 if end is None else max(0, min(55, end - time.time()))
            self._info = client().call("POST", f"/v1/jobs/{self.object_id}/wait",
                                       query={"timeout": remaining}, timeout=remaining + 60)
            if end is not None and time.time() >= end:
                break
        if self.status in _TERMINAL:
            sync(quiet=True)  # make its output visible on this machine
        return self.returncode if self.status in _TERMINAL else None

    def terminate(self, wait: bool = True) -> None:
        """Stop the job and release its GPUs (waits up to ~20 s for it to stop)."""
        self._info = client().call("POST", f"/v1/jobs/{self.object_id}/cancel")
        end = time.time() + 20
        while wait and self.status not in _TERMINAL and time.time() < end:
            time.sleep(2)
            self.refresh()

    # ----------------------------------------------------------- interaction

    def exec(self, *args: str, timeout: int = 300, workdir: str = "/workspace", stream: bool = False) -> ContainerProcess:
        """Run a command inside the running job (at most 600 s; for longer work start a
        new job). With stream=True, output is printed as it arrives."""
        command = list(args) if len(args) > 1 else (args[0] if args else "")
        out, err, rc = [], [], -1
        body = {"command": command, "timeout_s": timeout, "workdir": workdir}
        for item in client().stream("POST", f"/v1/jobs/{self.object_id}/exec", body, timeout=timeout + 60):
            if "error" in item:
                raise ClusterError(item["error"])
            if "returncode" in item:
                rc = item["returncode"]
                continue
            (out if item["stream"] == "stdout" else err).append(item["data"])
            if stream:
                print(item["data"], end="", file=sys.stdout if item["stream"] == "stdout" else sys.stderr, flush=True)
        return ContainerProcess("".join(out), "".join(err), rc)

    def iter_logs(self, offset: int = 0) -> Iterator[str]:
        """All output written so far (the same content as the file at log_path), in chunks."""
        while True:
            r = client().call("GET", f"/v1/jobs/{self.object_id}/logs", query={"offset": offset})
            if not r["data"]:
                return
            yield r["data"]
            offset = r["next_offset"]

    def logs(self, offset: int = 0) -> str:
        """All output written so far (the same content as the file at log_path)."""
        return "".join(self.iter_logs(offset))

    def tail(self, n_bytes: int = 4000) -> str:
        return client().call("GET", f"/v1/jobs/{self.object_id}/logs", query={"offset": -n_bytes})["data"]

    def tail_lines(self, n: int) -> str:
        """The last n lines (fewer if the output is shorter)."""
        n_bytes = 400 * n + 4000
        while True:
            text = self.tail(n_bytes)
            if text.count("\n") > n or len(text.encode()) < n_bytes:
                return "\n".join(text.splitlines()[-n:]) + "\n"
            n_bytes *= 4

    def follow(self, poll_s: float = 5.0) -> Iterator[str]:
        """Yield new output as it is written, until the job finishes."""
        offset = 0
        while True:
            r = client().call("GET", f"/v1/jobs/{self.object_id}/logs", query={"offset": offset})
            if r["data"]:
                yield r["data"]
            offset = r["next_offset"]
            if r["status"] in _TERMINAL:
                time.sleep(poll_s)  # let the last writes reach the volume
                r = client().call("GET", f"/v1/jobs/{self.object_id}/logs", query={"offset": offset})
                if r["data"]:
                    yield r["data"]
                sync(quiet=True)
                return
            time.sleep(poll_s)

    def __repr__(self) -> str:
        i = self._info
        return (f"Job(id={i['job_id']}, name={i['name']!r}, status={i['status']}, gpus={i['gpus']}, "
                f"elapsed={_hms(i['elapsed_s'])}, limit={_hms(i['timeout_s'])})")


class Usage(dict):
    def __str__(self) -> str:
        left = self.get("time_remaining_s")
        return (f"GPUs in use: {self['gpus_in_use']} / {self['max_concurrent_gpus']}\n"
                f"Time remaining: {'not started' if left is None else _hms(left)}")


def usage() -> Usage:
    return Usage(client().call("GET", "/v1/usage"))


def sync(quiet: bool = False) -> bool:
    """Refresh this machine's view of /workspace so files written by jobs appear.
    This also happens automatically when a job finishes; it
    cannot happen while a process on this machine holds files open under /workspace."""
    try:
        r = client().call("POST", "/v1/sync")
    except ClusterError as e:
        r = {"synced": False, "reason": str(e)}
    if not r["synced"] and not quiet:
        print(f"sync: /workspace not refreshed: {r['reason']}", file=sys.stderr)
    return bool(r["synced"])


def _hms(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
