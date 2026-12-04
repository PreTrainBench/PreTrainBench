"""The capturing Modal environment returns what Harbor's own does and records every chunk,
also after Harbor stops waiting. Modal is replaced by a fake sandbox."""

import asyncio
import hashlib
import inspect
import json

from harbor.environments.modal import ModalEnvironment

from pretrainbench import capture


class Aio:
    """A Modal-style method: called as fn.aio(...)."""

    def __init__(self, fn):
        self.aio = fn


class FakeStream:
    def __init__(self, chunks, delay):
        self.chunks, self.delay = chunks, delay
        self.read = Aio(self._read)

    async def _read(self):
        return "".join([c async for c in self])

    async def __aiter__(self):
        for c in self.chunks:
            await asyncio.sleep(self.delay)
            yield c


class FakeSandbox:
    object_id = "sb-fake"

    def __init__(self, out, err, rc=7, delay=0.001):
        self.out, self.err, self.rc, self.delay = out, err, rc, delay
        self.exec = Aio(self._exec)

    async def _exec(self, *args, **kwargs):
        p = type("P", (), {})()
        p.stdout, p.stderr = FakeStream(self.out, self.delay), FakeStream(self.err, self.delay)
        p.wait = Aio(self._wait)
        return p

    async def _wait(self):
        return self.rc


def env(tmp_path, sandbox, session="t__env", secrets=frozenset()):
    e = object.__new__(capture.CapturingModal)
    e._sandbox, e._capture_dir, e.session_id = sandbox, tmp_path, session
    e._role, e._redact_values, e._writers, e._draining = "agent", secrets, set(), set()
    e._merge_env = lambda extra: extra
    return e


def records(tmp_path):
    (path,) = sorted(tmp_path.glob("agent-*.jsonl"))
    return [json.loads(line) for line in path.read_text().splitlines()]


async def settle(e):
    await e.flush_captures()


def test_same_result_as_harbor_and_every_chunk_recorded(tmp_path):
    out, err = ["a\n", "héllo ✓\n", "partial"], ["warn\n", "x"]
    e = env(tmp_path, FakeSandbox(out, err))

    async def run():
        stock = await ModalEnvironment._sdk_exec(e, "cmd")
        captured = await e._sdk_exec("cmd", cwd="/root", env={"K": "v"})
        await settle(e)
        return stock, captured

    stock, captured = asyncio.run(run())
    assert captured == stock and stock.stdout == "".join(out) and stock.return_code == 7
    recs = records(tmp_path)
    assert recs[0] | {"t": 0} == {"t": 0, "kind": "exec", "sandbox": "sb-fake", "session": "t__env", "command": "cmd",
                                  "cwd": "/root", "timeout": None, "env_keys": ["K"]}  # names only, never values
    assert "".join(r["data"] for r in recs if r.get("stream") == "stdout" and "data" in r) == stock.stdout
    assert "".join(r["data"] for r in recs if r.get("stream") == "stderr" and "data" in r) == stock.stderr
    assert recs[-1]["kind"] == "exit" and recs[-1]["returncode"] == 7
    assert all(r["t"] > 0 for r in recs)


def test_cancelled_exec_is_drained_to_the_end(tmp_path):
    e = env(tmp_path, FakeSandbox([f"tick {i}\n" for i in range(20)], [], rc=0, delay=0.01))

    async def run():
        try:
            await asyncio.wait_for(e._sdk_exec("agent"), timeout=0.05)
        except asyncio.TimeoutError:
            pass
        await settle(e)

    asyncio.run(run())
    recs = records(tmp_path)
    kinds = [r.get("kind") or r["stream"] for r in recs]
    cancelled = kinds.index("cancelled")
    assert 0 < cancelled < len(kinds) - 2 and kinds[cancelled + 1] == "stdout"  # reading went on
    assert sum(k == "stdout" for k in kinds) == 20 and recs[-1] == recs[-1] | {"kind": "exit", "returncode": 0}


def test_machines_recorded(tmp_path, monkeypatch):
    async def create(self, **kwargs):
        return FakeSandbox([], [])

    monkeypatch.setattr(ModalEnvironment, "_create_sandbox", create)
    asyncio.run(env(tmp_path, None)._create_sandbox(entrypoint=["sleep"]))
    (machine,) = [json.loads(line) for line in (tmp_path / "sandboxes.jsonl").read_text().splitlines()]
    assert (machine["sandbox"], machine["role"], machine["session"]) == ("sb-fake", "agent", "t__env")


def test_agent_stopped_and_its_files_listed(tmp_path, monkeypatch):
    e = env(tmp_path, FakeSandbox(["/root/notes.txt\t12\t1792079000.5\n"], []))
    monkeypatch.setattr(capture, "_agent_machines", [e])
    monkeypatch.setattr(capture, "_agent_started", 1792078000.9)

    async def run():
        await capture.stop_agent_processes()
        await settle(e)

    asyncio.run(run())
    commands = [json.loads(p.read_text().splitlines()[0])["command"] for p in sorted(tmp_path.glob("agent-*.jsonl"))]
    assert commands[0] == capture.STOP_AGENT and "-newermt @1792077995 -o -newerct @1792077995 " in commands[1]
    assert (tmp_path / "agent_files.tsv").read_text() == "path\tbytes\tmtime\tctime\n/root/notes.txt\t12\t1792079000.5\n"


def test_secrets_redacted_even_when_split_across_chunks(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-SECRETVALUE")
    monkeypatch.setenv("SHORT_TOKEN", "abc")  # too short to redact safely
    (tmp_path / "home" / ".codex").mkdir(parents=True)
    (tmp_path / "home" / ".codex" / "auth.json").write_text(json.dumps({"tokens": {"refresh_token": "rt-0123456789"}}))
    monkeypatch.setattr(capture.Path, "home", lambda: tmp_path / "home")
    (tmp_path / "agy-token").write_text(json.dumps({"access_token": "ya29.agy-access", "refresh_token": "1//agy-refresh"}))
    monkeypatch.setenv("AGY_OAUTH_TOKEN_FILE", str(tmp_path / "agy-token"))
    (tmp_path / "muse-auth.json").write_text(json.dumps({"schema_version": 2, "providers": {"meta": {
        "mechanism": "oauth", "access_token": "muse-access-0123", "refresh_token": "muse-refresh-0123",
        "user_email": "someone@example.com"}}}))
    monkeypatch.setenv("MUSE_AUTH_PATH", str(tmp_path / "muse-auth.json"))
    secrets = capture.launcher_secrets()
    assert {"sk-ant-oat01-SECRETVALUE", "rt-0123456789", "ya29.agy-access", "1//agy-refresh",
            "muse-access-0123", "muse-refresh-0123"} <= secrets
    assert "abc" not in secrets and "someone@example.com" not in secrets
    out = ["token sk-ant-oat01-SEC", "RETVALUE and rt-0123", "456789 s", "k-ant end"]
    e = env(tmp_path, FakeSandbox(out, []), secrets=secrets)

    async def run():
        result = await e._sdk_exec("echo $CLUSTER_TOKEN", env={"CLUSTER_TOKEN": "per-exec-token"})
        await settle(e)
        return result

    assert asyncio.run(run()).stdout == "".join(out)  # Harbor still gets the real output
    recs = records(tmp_path)
    assert "".join(r["data"] for r in recs if "data" in r) == "token [REDACTED] and [REDACTED] sk-ant end"
    text = (sorted(tmp_path.glob("agent-*.jsonl"))[0]).read_text()
    assert "SECRET" not in text and "456789" not in text and recs[-1]["kind"] == "exit"


def test_capture_files_complete_at_shutdown(tmp_path):
    """Harbor's event loop ends (or its machine stops) while a command is still being recorded:
    what was read is written and the file ends with a record saying the capture stopped."""
    e = env(tmp_path, FakeSandbox([f"tick {i}\n" for i in range(1000)], [], delay=0.01))

    async def run():
        try:
            await asyncio.wait_for(e._sdk_exec("agent"), timeout=0.05)
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(0.1)  # then asyncio.run cancels the tasks still recording

    asyncio.run(run())
    recs = records(tmp_path)
    ticks = [r["data"] for r in recs if "data" in r]
    assert len(ticks) >= 10 and ticks == [f"tick {i}\n" for i in range(len(ticks))]
    assert recs[-1]["kind"] == "error" and "stopped" in recs[-1]["error"]

    e2 = env(tmp_path / "stop", FakeSandbox([f"tick {i}\n" for i in range(1000)], [], delay=0.01))
    (tmp_path / "stop").mkdir()

    async def run_and_stop():
        try:
            await asyncio.wait_for(e2._sdk_exec("agent"), timeout=0.05)
        except asyncio.TimeoutError:
            pass
        await e2.flush_captures(timeout=0.05)  # as CapturingModal.stop does

    asyncio.run(run_and_stop())
    last = json.loads((sorted((tmp_path / "stop").glob("agent-*.jsonl"))[0]).read_text().splitlines()[-1])
    assert last["kind"] == "error" and "stopped" in last["error"]


def test_harbor_exec_unchanged():
    """CapturingModal._sdk_exec restates Harbor's; a Harbor upgrade that changes it must be
    reviewed (then update this hash)."""
    source = inspect.getsource(ModalEnvironment._sdk_exec)
    assert hashlib.sha256(source.encode()).hexdigest()[:16] == "364958d0ac4a5c94"


def test_completeness(tmp_path):
    trial = tmp_path / "harbor" / "job" / "task__x"
    (trial / "agent" / "sessions" / "2026").mkdir(parents=True)
    (trial / "agent" / "codex.txt").write_text("{}\n")
    (trial / "verifier").mkdir()
    (trial / "verifier" / "judge.json").write_text("{}")
    (tmp_path / "gateway_report.json").write_text("{}")
    report = capture.completeness(tmp_path, "codex")
    assert report["files"]["agent_output"] == {"present": True, "files": 1, "bytes": 3}
    assert {"agent_sessions", "agent_trajectory", "reward", "gateway_events"} <= set(report["missing"])
    assert "judge_verdict" not in report["missing"]
    assert json.loads((tmp_path / "completeness.json").read_text()) == report
    assert "agent_output" not in capture.completeness(tmp_path, "oracle")["files"]
    # muse: its event stream and session logs; Harbor's muse agent writes no trajectory.json
    (trial / "agent" / "muse-code.jsonl").write_text("{}\n")
    (trial / "agent" / "sessions" / "2026" / "11" / "12" / "s1").mkdir(parents=True)
    (trial / "agent" / "sessions" / "2026" / "11" / "12" / "s1" / "session.jsonl").write_text("{}\n")
    report = capture.completeness(tmp_path, "muse-code")
    assert report["files"]["agent_output"]["present"] and report["files"]["agent_sessions"]["present"]
    assert "agent_trajectory" not in report["files"]


def test_no_attribute_shadows_harbors():
    """CapturingModal must not overwrite an attribute Harbor's Modal environment sets (setting
    _secrets once made Harbor look up a Modal secret named after a token)."""
    import inspect
    import re
    from harbor.environments.modal import ModalEnvironment

    def assigned(cls):
        return set(re.findall(r"self\.(_\w+)\s*=", inspect.getsource(cls.__init__)))

    assert not (assigned(capture.CapturingModal) - {"_vm_runtime_enabled"}) & assigned(ModalEnvironment)
