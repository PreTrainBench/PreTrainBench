"""Compute backends: real Modal sandboxes, and an in-memory fake for tests."""

from __future__ import annotations

import asyncio
import posixpath
import re
import shlex
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from pretrainbench.config import BASE_IMAGE, IMAGE_STEPS, METRICS_INTERVAL_S, WORKSPACE
from pretrainbench.gateway.metrics import SAMPLER
from pretrainbench.gateway.models import ImageSpec


@dataclass
class SandboxSpec:
    app_name: str
    tags: dict[str, str]
    image: ImageSpec
    command: list[str] | None  # None: idle until terminated or timed out
    gpu: str  # Modal GPU string, e.g. "H100!:8"
    cpu: float
    memory_mb: int
    timeout_s: int
    volume_name: str
    workdir: str
    env: dict[str, str]
    log_path: str
    nodes: int = 1  # >1: a multi-node job on whole machines (Modal clustered function)
    gpu_type: str = ""  # e.g. "H100!" (multi-node jobs)
    gpus_per_node: int = 0
    start_url: str = ""  # multi-node: each machine POSTs here before running the command
    start_token: str = ""  # the job's token, for start reports and metrics samples
    metrics_url: str = ""  # every machine POSTs GPU/host samples here (metrics.py); "": none


@dataclass
class HoldSpec:
    """Machines held for a whole run (multinode.py, hold_n<N>), which report to the gateway."""

    app_name: str
    nodes: int  # their GPUs, CPU and RAM were fixed when the launcher deployed hold_n<N>
    report_url: str  # each machine POSTs its NodeReport here
    token: str


def multinode_command(spec: SandboxSpec) -> list[str]:
    """Multi-node jobs run on a fixed image, so extra packages are installed at start."""
    return install_and_run(spec.image, spec.command)


def install_and_run(image: ImageSpec, command: list[str] | None) -> list[str]:
    """The command of a job that cannot have an image of its own: its packages, then the command."""
    steps = []
    if image.apt:
        steps.append("apt-get update -qq && apt-get install -y -qq " + " ".join(shlex.quote(a) for a in image.apt))
    if image.pip:
        steps.append("uv pip install --python /opt/venv/bin/python " + " ".join(shlex.quote(p) for p in image.pip))
    steps += list(image.commands)
    steps.append("exec " + shlex.join(command or ["true"]))
    return ["bash", "-c", " && ".join(steps)]


def sampler_script() -> str:
    """Starts the metrics sampler in the background (if the image has python3 and the machine
    was given JOB_METRICS_URL), detached from the job's output; its pid is in $mpid. The URL and
    token reach it through the environment, which is then cleared for the job's command."""
    run = shlex.join(["exec", "python3", "-I", "-c", SAMPLER, "0", str(METRICS_INTERVAL_S)])
    return ('mpid=\nif [ -n "${JOB_METRICS_URL:-}" ]; then\n'
            f"( command -v python3 >/dev/null || exit 0; cd / && {run} ) </dev/null >/dev/null 2>&1 &\n"
            "mpid=$!; disown $mpid\nfi\nunset JOB_METRICS_URL JOB_METRICS_TOKEN\n")


def entry_script(command: list[str] | None, log_path: str) -> str:
    """Shell script the sandbox runs: the job's command, with output appended to its log
    file on the shared volume (and to the sandbox's own stdout), and the metrics sampler
    beside it, killed when the command ends."""
    sampler = sampler_script()
    if command is None:
        return sampler + "exec sleep infinity"
    log = shlex.quote(log_path)
    return (
        f"mkdir -p \"$(dirname {log})\"\n"
        + sampler +
        f"( {shlex.join(command)} ) 2>&1 | tee -a {log}\n"
        "rc=${PIPESTATUS[0]}\n"
        "[ -n \"$mpid\" ] && kill $mpid 2>/dev/null\n"
        f"sync {WORKSPACE} 2>/dev/null || sync\n"
        "exit $rc\n"
    )


class Backend(Protocol):
    async def create(self, spec: SandboxSpec) -> str: ...
    async def self_url(self) -> str: ...
    async def poll(self, sandbox_id: str) -> int | None: ...
    async def wait(self, sandbox_id: str, timeout_s: float) -> int | None: ...
    def end_detail(self, sandbox_id: str) -> dict | None: ...
    async def terminate(self, sandbox_id: str) -> None: ...
    def exec(self, sandbox_id: str, command: str, timeout_s: int, workdir: str) -> AsyncIterator[dict]: ...
    async def list_sandboxes(self, app_name: str) -> list[tuple[str, dict[str, str]]]: ...
    async def read_range(self, volume_name: str, path: str, offset: int, max_bytes: int) -> tuple[bytes, int]: ...
    async def volume_bytes(self, volume_name: str) -> int: ...
    async def reload_tagged(self, app_name: str, tags: dict[str, str]) -> list[tuple[str, str | None]]: ...
    async def hold(self, spec: HoldSpec) -> str: ...
    async def release(self, hold_id: str) -> None: ...


class ModalBackend:
    def __init__(self) -> None:
        import modal
        from modal_proto import api_pb2

        self.modal = modal
        self.modal_proto = api_pb2
        self._apps: dict[str, object] = {}
        self._sandboxes: dict[str, object] = {}
        self._images: dict[str, object] = {}
        self._self_url: str | None = None
        self._end_details: dict[str, dict] = {}  # what Modal said about how a job ended, raw

    async def _app(self, name: str):
        if name not in self._apps:
            self._apps[name] = await self.modal.App.lookup.aio(name, create_if_missing=True)
        return self._apps[name]

    async def _sb(self, sandbox_id: str):
        if sandbox_id not in self._sandboxes:
            self._sandboxes[sandbox_id] = await self.modal.Sandbox.from_id.aio(sandbox_id)
        return self._sandboxes[sandbox_id]

    def _image(self, spec: ImageSpec):
        key = spec.model_dump_json()
        if key not in self._images:
            base = spec.base or BASE_IMAGE
            img = self.modal.Image.from_registry(base)
            if base == BASE_IMAGE:
                img = img.run_commands(*IMAGE_STEPS)
            if spec.apt:
                img = img.apt_install(*spec.apt)
            if spec.pip:
                img = img.pip_install(*spec.pip)
            if spec.commands:
                img = img.run_commands(*spec.commands)
            self._images[key] = img
        return self._images[key]

    async def create(self, spec: SandboxSpec) -> str:
        if spec.nodes > 1:
            return await self._create_multinode(spec)
        app = await self._app(spec.app_name)
        volume = self.modal.Volume.from_name(spec.volume_name)
        sb = await self.modal.Sandbox.create.aio(
            "bash",
            "-c",
            entry_script(spec.command, spec.log_path),
            app=app,
            tags=spec.tags,
            image=self._image(spec.image),
            gpu=None if spec.gpu.lower().startswith("cpu") else spec.gpu,  # "cpu": test mode, no GPU
            cpu=(spec.cpu, spec.cpu),  # request = limit: no bursting into spare capacity
            memory=(spec.memory_mb, spec.memory_mb),
            timeout=spec.timeout_s,
            volumes={WORKSPACE: volume},
            workdir=spec.workdir,
            env={**spec.env, **({"JOB_METRICS_URL": spec.metrics_url, "JOB_METRICS_TOKEN": spec.start_token}
                                 if spec.metrics_url else {})} or None,
        )
        self._sandboxes[sb.object_id] = sb
        return sb.object_id

    async def _create_multinode(self, spec: SandboxSpec) -> str:
        fn = self.modal.Function.from_name(spec.app_name, f"run_n{spec.nodes}").with_options(  # multinode.py, in the run's jobs app
            gpu=f"{spec.gpu_type}:{spec.gpus_per_node}",
            cpu=(spec.cpu, spec.cpu),  # request = limit: no bursting into spare capacity
            memory=(spec.memory_mb, spec.memory_mb),
            timeout=spec.timeout_s,
            volumes={WORKSPACE: self.modal.Volume.from_name(spec.volume_name)},
            env={"GPUS_PER_NODE": str(spec.gpus_per_node)},
        )
        # The job's environment goes as an argument, set only for its command: in the container's
        # environment it would also apply to the code that reports the start (e.g. HTTPS_PROXY).
        call = await fn.spawn.aio(multinode_command(spec), spec.log_path, spec.workdir,
                                  spec.start_url, spec.start_token, spec.metrics_url, spec.env)
        return call.object_id  # "fc-..."

    async def hold(self, spec: HoldSpec) -> str:
        """Ask for the run's machines. The call waits in Modal's queue until all of them are free
        together, then runs for the whole run; the machines say when they are up (NodeReport)."""
        fn = self.modal.Function.from_name(spec.app_name, f"hold_n{spec.nodes}")
        call = await fn.spawn.aio(spec.report_url, spec.token)
        return call.object_id

    async def release(self, hold_id: str) -> None:
        await self.modal.FunctionCall.from_id(hold_id).cancel.aio(terminate_containers=True)

    async def _call_result(self, call_id: str, timeout_s: float) -> int | None:
        """Exit code of a multi-node job, or None while it runs."""
        exc = self.modal.exception
        call = self.modal.FunctionCall.from_id(call_id)
        try:
            return int(await call.get.aio(timeout=timeout_s))
        except exc.FunctionTimeoutError as e:  # the job hit its time limit
            self._note_end(call_id, e)
            return 124
        except exc.OutputExpiredError as e:
            self._note_end(call_id, e)
            return 1
        except (TimeoutError, exc.TimeoutError):  # get() timed out: still pending or running
            return None
        except (exc.InputCancellation, asyncio.CancelledError) as e:
            self._note_end(call_id, e)
            return 137
        except (exc.ConnectionError, exc.InternalFailure, ConnectionError):
            return None  # Modal could not be asked just now: unknown, so still running; asked again next tick
        except Exception as e:  # noqa: BLE001 - a node failed: "node r exited with code N"
            self._note_end(call_id, e)
            m = re.search(r"exited with code (-?\d+)", str(e))
            if "cancel" in str(e).lower():
                return 137
            return int(m.group(1)) if m else 1

    def _note_end(self, job_id: str, e: BaseException) -> None:
        """A multi-node job's failure as Modal raised it: type and text."""
        self._end_details[job_id] = {"type": type(e).__name__, "message": str(e)[:2000]}

    def _note_sandbox_end(self, sb) -> None:
        """Modal's result record for a finished sandbox (status, exit code, exception text),
        which the client keeps in a private attribute. Best effort: nothing is noted if it
        cannot be read, and the job's exit code and accounting never depend on it."""
        try:
            from modal._utils.async_utils import synchronizer

            result = getattr(synchronizer._translate_in(sb), "_result", None)
            if result is None:
                return
            self._end_details[sb.object_id] = {
                "status": self.modal_proto.GenericResult.GenericStatus.Name(result.status),
                "exitcode": result.exitcode,
                "exception": (getattr(result, "exception", "") or "")[:2000],
                "propagation_reason": (getattr(result, "propagation_reason", "") or "")[:500],
            }
        except Exception:  # noqa: BLE001 - a client internal that may change
            pass

    def end_detail(self, sandbox_id: str) -> dict | None:
        return self._end_details.get(sandbox_id)

    async def self_url(self) -> str:
        """The gateway's public URL, for multi-node machines to report their start."""
        if self._self_url is None:
            from pretrainbench.config import gateway_app_name

            fn = self.modal.Function.from_name(gateway_app_name(), "api")
            self._self_url = (await fn.get_web_url.aio()).rstrip("/")
        return self._self_url

    async def poll(self, sandbox_id: str) -> int | None:
        if sandbox_id.startswith("fc-"):
            return await self._call_result(sandbox_id, 0)
        sb = await self._sb(sandbox_id)
        rc = await sb.poll.aio()
        if rc is not None:
            self._note_sandbox_end(sb)
        return rc

    async def wait(self, sandbox_id: str, timeout_s: float) -> int | None:
        if sandbox_id.startswith("fc-"):
            return await self._call_result(sandbox_id, timeout_s)
        sb = await self._sb(sandbox_id)
        try:
            await asyncio.wait_for(sb.wait.aio(raise_on_termination=False), timeout_s)
        except asyncio.TimeoutError:
            return None  # still running
        except Exception:  # noqa: BLE001 - e.g. SandboxTimeoutError when the job hit its limit
            pass
        rc = await sb.poll.aio()
        if rc is not None:
            self._note_sandbox_end(sb)
        return rc

    async def terminate(self, sandbox_id: str) -> None:
        if sandbox_id.startswith("fc-"):
            await self.modal.FunctionCall.from_id(sandbox_id).cancel.aio(terminate_containers=True)
            return
        await (await self._sb(sandbox_id)).terminate.aio()

    async def exec(self, sandbox_id: str, command: str, timeout_s: int, workdir: str) -> AsyncIterator[dict]:
        sb = await self._sb(sandbox_id)
        proc = await sb.exec.aio("bash", "-c", command, timeout=timeout_s, workdir=workdir)
        queue: asyncio.Queue = asyncio.Queue()

        async def pump(stream, name: str) -> None:
            try:
                async for chunk in stream:
                    await queue.put({"stream": name, "data": chunk})
            finally:
                await queue.put(None)

        tasks = [asyncio.create_task(pump(proc.stdout, "stdout")), asyncio.create_task(pump(proc.stderr, "stderr"))]
        done = 0
        while done < 2:
            item = await queue.get()
            if item is None:
                done += 1
            else:
                yield item
        await asyncio.gather(*tasks)
        yield {"returncode": await proc.wait.aio()}

    async def list_sandboxes(self, app_name: str) -> list[tuple[str, dict[str, str]]]:
        app = await self._app(app_name)
        out = []
        async for sb in self.modal.Sandbox.list.aio(app_id=app.app_id):
            out.append((sb.object_id, await sb.get_tags.aio()))
        return out

    async def read_range(self, volume_name: str, path: str, offset: int, max_bytes: int) -> tuple[bytes, int]:
        """Bytes [offset, offset + max_bytes) of a file on the volume, and the file size. A
        negative offset counts from the end. Streams and stops early, so memory stays bounded.
        Missing (or not yet committed) files read as empty."""
        volume = self.modal.Volume.from_name(volume_name)
        rel = path[len(WORKSPACE):].lstrip("/") if path.startswith(WORKSPACE) else path
        parent, name = posixpath.split(rel)
        try:
            entries = await volume.listdir.aio(parent or "/")
        except Exception:  # noqa: BLE001
            return b"", 0
        size = next((e.size for e in entries if posixpath.basename(e.path) == name), None)
        if size is None:
            return b"", 0
        start = max(0, size + offset) if offset < 0 else min(offset, size)
        length = min(max_bytes, size - start)
        if length <= 0:
            return b"", size
        out, pos = bytearray(), 0
        stream = volume.read_file.aio(rel)
        try:
            async for chunk in stream:
                if pos + len(chunk) > start:
                    out += chunk[max(0, start - pos):]
                pos += len(chunk)
                if len(out) >= length:
                    break
        except Exception:  # noqa: BLE001
            pass
        finally:
            await stream.aclose()
        return bytes(out[:length]), size

    async def reload_tagged(self, app_name: str, tags: dict[str, str]) -> list[tuple[str, str | None]]:
        """Refresh the volume view of running sandboxes with these tags (the agent's machine).
        Returns (sandbox id, error or None) for each."""
        app = await self._app(app_name)
        out = []
        async for sb in self.modal.Sandbox.list.aio(app_id=app.app_id, tags=tags):
            try:
                await sb.reload_volumes.aio()
                out.append((sb.object_id, None))
            except Exception as exc:  # noqa: BLE001 - typically "open files preventing the operation"
                out.append((sb.object_id, f"{type(exc).__name__}: {exc}"))
        return out

    async def volume_bytes(self, volume_name: str) -> int:
        volume = self.modal.Volume.from_name(volume_name)
        entries = await volume.listdir.aio("/", recursive=True)
        return sum(getattr(e, "size", 0) or 0 for e in entries)


@dataclass
class FakeSandbox:
    spec: SandboxSpec
    returncode: int | None = None


class FakeBackend:
    """In-memory stand-in for tests: sandboxes run until finish()/terminate()."""

    def __init__(self) -> None:
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.files: dict[tuple[str, str], bytes] = {}
        self.fail_create: str | None = None
        self.reloads: list[dict[str, str]] = []
        self.reload_error: str | None = None
        self.volume_size = 0
        self.end_details: dict[str, dict] = {}
        self.fail_terminate = 0  # the next n terminate calls raise
        self.holds: dict[str, HoldSpec] = {}
        self.released: list[str] = []
        self._n = 0

    async def hold(self, spec: HoldSpec) -> str:
        self.holds[f"hold-{len(self.holds) + 1}"] = spec
        return f"hold-{len(self.holds)}"

    async def release(self, hold_id: str) -> None:
        self.released.append(hold_id)

    async def create(self, spec: SandboxSpec) -> str:
        if self.fail_create:
            raise RuntimeError(self.fail_create)
        self._n += 1
        sid = f"fc-{self._n}" if spec.nodes > 1 else f"sb-{self._n}"
        self.sandboxes[sid] = FakeSandbox(spec)
        return sid

    def finish(self, sandbox_id: str, returncode: int = 0) -> None:
        self.sandboxes[sandbox_id].returncode = returncode

    async def self_url(self) -> str:
        return "http://gateway.test"

    def end_detail(self, sandbox_id: str) -> dict | None:
        return self.end_details.get(sandbox_id)

    async def poll(self, sandbox_id: str) -> int | None:
        return self.sandboxes[sandbox_id].returncode

    async def wait(self, sandbox_id: str, timeout_s: float) -> int | None:
        return self.sandboxes[sandbox_id].returncode

    async def terminate(self, sandbox_id: str) -> None:
        if self.fail_terminate:
            self.fail_terminate -= 1
            raise RuntimeError("terminate failed")
        sb = self.sandboxes[sandbox_id]
        if sb.returncode is None:
            sb.returncode = 137

    async def exec(self, sandbox_id: str, command: str, timeout_s: int, workdir: str) -> AsyncIterator[dict]:
        if sandbox_id.startswith("fc-"):
            raise RuntimeError("exec is not available for multi-node jobs")
        if self.sandboxes[sandbox_id].returncode is not None:
            raise RuntimeError("sandbox has finished")
        yield {"stream": "stdout", "data": f"ran: {command}\n"}
        yield {"returncode": 0}

    async def list_sandboxes(self, app_name: str) -> list[tuple[str, dict[str, str]]]:
        return [
            (sid, sb.spec.tags)
            for sid, sb in self.sandboxes.items()
            if sb.spec.app_name == app_name and sb.returncode is None and not sid.startswith("fc-")
        ]

    async def read_range(self, volume_name: str, path: str, offset: int, max_bytes: int) -> tuple[bytes, int]:
        data = self.files.get((volume_name, path), b"")
        start = max(0, len(data) + offset) if offset < 0 else min(offset, len(data))
        return data[start : start + max_bytes], len(data)

    async def volume_bytes(self, volume_name: str) -> int:
        return self.volume_size

    async def reload_tagged(self, app_name: str, tags: dict[str, str]) -> list[tuple[str, str | None]]:
        self.reloads.append(tags)
        return [("agent-sb", self.reload_error)]
