"""keepalive.py keeps claude's input open while a cron job, background task or wakeup is pending.

A fake claude replays a scripted stream and records which step it had reached when its input closed.
The real CLI was checked by hand the same way (see the module docstring of pretrainbench.claude_code).
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from pretrainbench import claude_code

KEEPALIVE = Path(claude_code.__file__).with_name("keepalive.py")

FAKE_CLAUDE = textwrap.dedent("""
    import json, os, select, sys, threading, time
    steps = json.load(open(sys.argv[1])); out = sys.argv[2]; cfg = os.environ["CLAUDE_CONFIG_DIR"]
    def emit(text):  # like Node.js: writes that wait out a full non-blocking pipe
        view = memoryview(text.encode())
        while view:
            try:
                view = view[os.write(1, view):]
            except BlockingIOError:
                select.select([], [1], [], 1)
    first = sys.stdin.readline()
    state = {"step": 0, "eof": None}
    def watch():
        sys.stdin.read()
        state["eof"] = state["step"]
    threading.Thread(target=watch, daemon=True).start()
    for i, s in enumerate(steps):
        state["step"] = i
        if "transcript" in s:
            os.makedirs(f"{cfg}/projects/-app", exist_ok=True)
            with open(f"{cfg}/projects/-app/S.jsonl", "a") as f:
                f.write(json.dumps({"type": "user", "message": {"role": "user", "content": s["transcript"]}}) + "\\n")
        elif "sleep" in s:
            time.sleep(s["sleep"])
        elif "nonblocking_stderr" in s:  # what Node.js does to its own output pipes
            os.set_blocking(2, False)
        else:
            if s.get("type") == "user":
                os.makedirs(f"{cfg}/projects/-app", exist_ok=True)
                with open(f"{cfg}/projects/-app/S.jsonl", "a") as f:
                    f.write(json.dumps(s) + "\\n")
            emit(json.dumps(s) + "\\n")
    state["step"] = len(steps)
    while state["eof"] is None:
        time.sleep(0.05)
    json.dump({"first": json.loads(first), "eof_at_step": state["eof"]}, open(out, "w"))
""")

INIT = {"type": "system", "subtype": "init", "session_id": "S"}
END = {"type": "result", "subtype": "success"}


def tool_use(name, inp, i="t1"):
    return {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": i, "name": name, "input": inp}]}}


def tool_result(text, i="t1", error=False):
    return {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": i, "content": text, "is_error": error}]}}


def created(cid, one_shot=True):
    kind = "one-shot task" if one_shot else "recurring job"
    return f"Scheduled {kind} {cid} (5 12 6 11 *). Next run: Nov 6 12:05pm. Session-only."


def run(tmp_path, steps):
    """Return (the step the fake claude was at when its input closed, its first input line, stdout)."""
    (tmp_path / "steps.json").write_text(json.dumps(steps))
    (tmp_path / "fake.py").write_text(FAKE_CLAUDE)
    res = subprocess.run(
        [sys.executable, "-I", str(KEEPALIVE), "--",
         sys.executable, str(tmp_path / "fake.py"), str(tmp_path / "steps.json"), str(tmp_path / "out.json")],
        input="do the task", capture_output=True, text=True, timeout=60,
        env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg"), "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0, res.stderr
    out = json.loads((tmp_path / "out.json").read_text())
    return out["eof_at_step"], out["first"], res.stdout


def test_plain_turn_closes_right_away(tmp_path):
    eof, first, stdout = run(tmp_path, [INIT, END, {"sleep": 0.5}])
    assert eof == 2  # closed after the first turn ended
    assert first == {"type": "user", "message": {"role": "user", "content": "do the task"}}
    assert stdout.splitlines() == [json.dumps(INIT), json.dumps(END)]  # output passes through unchanged


def test_one_shot_cron_waits_for_its_firing(tmp_path):
    steps = [INIT, tool_use("CronCreate", {"cron": "5 12 6 11 *", "prompt": "check jobs", "recurring": False}),
             tool_result(created("ab12")), END, {"sleep": 0.3},
             {"transcript": "check jobs"}, INIT, END]
    eof, *_ = run(tmp_path, steps)
    assert eof == len(steps)


def test_recurring_cron_waits_until_deleted(tmp_path):
    steps = [INIT, tool_use("CronCreate", {"cron": "*/30 * * * *", "prompt": "check jobs"}),
             tool_result(created("cd34", one_shot=False)), END,
             {"transcript": "check jobs"}, INIT, END,  # a firing does not end a recurring job
             {"transcript": "check jobs"}, INIT, tool_use("CronDelete", {"id": "cd34"}, "t2"),
             tool_result("Cancelled job cd34.", "t2"), END]
    eof, *_ = run(tmp_path, steps)
    assert eof == len(steps)


def test_background_task_and_wakeup_keep_it_open(tmp_path):
    bg = {"type": "system", "subtype": "background_tasks_changed", "tasks": [{"task_type": "local_bash"}]}
    none = {"type": "system", "subtype": "background_tasks_changed", "tasks": []}
    steps = [INIT, bg, END, none, INIT, tool_use("ScheduleWakeup", {"delaySeconds": 60}), END, INIT, END]
    eof, *_ = run(tmp_path, steps)
    assert eof == len(steps)


def test_cron_set_after_a_background_task(tmp_path):
    """The Fable run's pattern: a later turn schedules a cron job; the input must still be open."""
    bg = {"type": "system", "subtype": "background_tasks_changed", "tasks": [{"task_type": "local_bash"}]}
    none = {"type": "system", "subtype": "background_tasks_changed", "tasks": []}
    steps = [INIT, bg, END, none, INIT,
             tool_use("CronCreate", {"cron": "5 12 6 11 *", "prompt": "later", "recurring": False}),
             tool_result(created("ef56")), END, {"transcript": "later"}, INIT, END]
    eof, *_ = run(tmp_path, steps)
    assert eof == len(steps)


def test_unreadable_cron_counts_as_pending(tmp_path):
    steps = [INIT, tool_use("CronCreate", {"cron": "5 12 6 11 *", "prompt": "x", "recurring": False}),
             tool_result("Scheduled something new"), END, {"sleep": 0.5}]
    assert run_until_killed(tmp_path, steps) is None


def test_failed_cron_create_is_not_pending(tmp_path):
    steps = [INIT, tool_use("CronCreate", {"cron": "bad", "prompt": "x"}),
             tool_result("Invalid cron expression", error=True), END]
    eof, *_ = run(tmp_path, steps)
    assert eof == len(steps)


def run_until_killed(tmp_path, steps, wait=8):
    """Like run(), for a session that should stay open: stops it after `wait` seconds."""
    (tmp_path / "steps.json").write_text(json.dumps(steps))
    (tmp_path / "fake.py").write_text(FAKE_CLAUDE)
    p = subprocess.Popen(
        [sys.executable, "-I", str(KEEPALIVE), "--",
         sys.executable, str(tmp_path / "fake.py"), str(tmp_path / "steps.json"), str(tmp_path / "out.json")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg"), "PATH": "/usr/bin:/bin"}, start_new_session=True)
    p.stdin.write("do the task"); p.stdin.close()
    try:
        p.wait(timeout=wait)
        eof = json.loads((tmp_path / "out.json").read_text())["eof_at_step"]
    except subprocess.TimeoutExpired:
        import os, signal
        os.killpg(p.pid, signal.SIGKILL); p.wait()
        eof = None
    return eof


def test_harbors_run_command_is_wrapped(tmp_path):
    """Through Harbor's own ClaudeCode.run: keepalive.py is uploaded and the claude command goes through it."""
    import asyncio
    from types import SimpleNamespace

    calls, uploads = [], []

    class Env:
        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            calls.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, source_path, target_path):
            uploads.append((Path(source_path), target_path))

        def __getattr__(self, name):  # anything else Harbor asks of the environment
            async def nothing(*a, **k):
                return SimpleNamespace(return_code=0, stdout="", stderr="")
            return nothing

    agent = claude_code.KeepAliveClaudeCode(logs_dir=tmp_path, model_name="anthropic/claude-x")
    asyncio.run(agent.run("do the task", Env(), SimpleNamespace()))
    assert (KEEPALIVE, "/opt/run_claude.py") in uploads
    [run_cmd] = [c for c in calls if "--print" in c]
    assert "| /opt/venv/bin/python -I /opt/run_claude.py -- claude --verbose --output-format=stream-json " in run_cmd
    assert run_cmd.endswith("--print 2>&1 | tee /logs/agent/claude-code.txt")


def test_a_stopped_session_is_resumed(tmp_path, monkeypatch):
    """launch.py --continue-from: the saved session goes back in CLAUDE_CONFIG_DIR and claude resumes it
    with the launcher's message instead of the instruction."""
    import asyncio
    from types import SimpleNamespace

    sid = "d2065245-2366-497b-9446-cf070fb441f3"
    agent_dir = tmp_path / "old" / "agent"
    project = agent_dir / "sessions" / "projects" / "-root"
    (project / sid / "subagents").mkdir(parents=True)
    (project / f"{sid}.jsonl").write_text("{}\n")
    (agent_dir / "claude-code.txt").write_text("first part\n")
    monkeypatch.setenv("PTB_CONTINUE_SESSIONS", str(agent_dir / "sessions"))
    monkeypatch.setenv("PTB_CONTINUE_SESSION", sid)
    monkeypatch.setenv("PTB_CONTINUE_MESSAGE", "resumed")
    calls, uploads, dirs = [], [], []

    class Env:
        default_user = None

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            calls.append((command, env or {}))
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def upload_file(self, source_path, target_path):
            uploads.append((Path(source_path).name, target_path))

        async def upload_dir(self, source_dir, target_dir):
            dirs.append((Path(source_dir), target_dir))

        def __getattr__(self, name):
            async def nothing(*a, **k):
                return SimpleNamespace(return_code=0, stdout="", stderr="")
            return nothing

    agent = claude_code.KeepAliveClaudeCode(logs_dir=tmp_path / "logs", model_name="anthropic/claude-x")
    asyncio.run(agent.run("do the task", Env(), SimpleNamespace()))
    assert dirs == [(project, "/logs/agent/sessions/projects/-root")]
    assert ("claude-code.txt", "/logs/agent/before-the-stop/claude-code.txt") in uploads
    [(run_cmd, run_env)] = [c for c in calls if "--print" in c[0]]
    assert f"--resume {sid} --print 2>&1 | tee /logs/agent/claude-code.txt" in run_cmd
    assert "resumed" in run_env.values() and "do the task" not in run_env.values()


def test_shipped_as_code_alone():
    src = KEEPALIVE.read_text()
    assert '"""' not in src and "#" not in src


def run_piped(tmp_path, steps, reader):
    """Like run(), but the wrapper's output and errors share one pipe (Harbor's `2>&1 | tee`), whose
    read end `reader(fd)` consumes. Returns (wrapper exit code, the step at which input closed, bytes read)."""
    import os
    import threading

    (tmp_path / "steps.json").write_text(json.dumps(steps))
    (tmp_path / "fake.py").write_text(FAKE_CLAUDE)
    r, w = os.pipe()
    p = subprocess.Popen(
        [sys.executable, "-I", str(KEEPALIVE), "--",
         sys.executable, str(tmp_path / "fake.py"), str(tmp_path / "steps.json"), str(tmp_path / "out.json")],
        stdin=subprocess.PIPE, stdout=w, stderr=w, env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg"), "PATH": "/usr/bin:/bin"})
    os.close(w)
    got = []
    t = threading.Thread(target=lambda: got.append(reader(r)))
    t.start()
    p.stdin.write(b"do the task")
    p.stdin.close()
    rc = p.wait(timeout=120)
    t.join(timeout=120)
    out = json.loads((tmp_path / "out.json").read_text())
    return rc, out["eof_at_step"], got[0] if got else b""


BIG = {"type": "assistant", "message": {"content": [{"type": "text", "text": "x" * 1_000_000}]}}


def test_large_output_through_a_shared_pipe_made_nonblocking(tmp_path):
    """Run 1108-144028-e630: claude (Node.js) set the shared output pipe non-blocking, a large line met
    a slow reader, and the wrapper died with BlockingIOError. Now every byte arrives and it ends normally."""
    import os
    import time

    def slow_reader(fd):
        data = b""
        while chunk := os.read(fd, 65536):
            data += chunk
            time.sleep(0.002)
        return data

    steps = [{"nonblocking_stderr": True}, INIT] + [BIG] * 6 + [END]
    rc, eof, data = run_piped(tmp_path, steps, slow_reader)
    assert rc == 0 and eof == len(steps)
    assert data.count(b'"type": "assistant"') == 6 and len(data) > 6_000_000


def test_session_continues_when_the_log_reader_goes_away(tmp_path):
    """If the pipe to the log breaks for good, crons and background tasks are still tracked and the
    input still closes only when nothing is pending."""
    import os

    def gone(fd):
        os.close(fd)
        return b""

    bg = {"type": "system", "subtype": "background_tasks_changed", "tasks": [{"task_type": "local_bash"}]}
    none = {"type": "system", "subtype": "background_tasks_changed", "tasks": []}
    steps = [INIT, BIG, bg, END, {"sleep": 0.3}, none, INIT, END]
    rc, eof, _ = run_piped(tmp_path, steps, gone)
    assert rc == 0 and eof == len(steps)
