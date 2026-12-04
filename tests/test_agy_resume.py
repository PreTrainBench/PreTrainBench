"""cli_resume.py resumes agy's conversation after a usage limit or a temporary server error.

A fake agy plays one scripted outcome per call (in the order called, probes included) and logs
its arguments and home. The real agy's stream-json events, and its resume by --conversation in
print mode, were checked by hand on agy 1.5.5 (see the module docstring of pretrainbench.antigravity).
"""
import asyncio
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

from pretrainbench import antigravity

RESUME = antigravity.RESUME

FAKE_AGY = textwrap.dedent("""
    import json, os, sys
    d = os.environ["FAKE_DIR"]
    plan = json.load(open(f"{d}/plan.json"))
    n = len(open(f"{d}/calls.jsonl").readlines()) if os.path.exists(f"{d}/calls.jsonl") else 0
    with open(f"{d}/calls.jsonl", "a") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "home": os.environ["HOME"]}) + "\\n")
    what = plan[n]
    conv = "probe" if "--conversation" not in sys.argv and "Reply with OK." in sys.argv[-1] else "c1"
    def out(e):
        print(json.dumps(e), flush=True)
    if what != "early":
        out({"event": "init", "conversation_id": conv, "init": {"model": "gemini-4-carbon"}})
    if what in ("ok", "step-limit"):
        out({"event": "step_update", "step_update": {"conversation_id": conv, "step_index": 1, "state": "DONE",
                                                     "step_type": "agent_response", "text_delta": "quota is fine"}})
    if what == "ok":
        out({"event": "result", "result": {"conversation_id": conv, "status": "SUCCESS", "response": "done"}})
        sys.exit(0)
    if what in ("limit", "step-limit"):
        out({"event": "result", "result": {"conversation_id": conv, "status": "ERROR",
                                           "error": "RESOURCE_EXHAUSTED: Quota exceeded for model"}})
        sys.exit(1)
    if what in ("temporary", "early"):
        print("E1111 rpc error: code = Unavailable desc = 503 Service Unavailable", file=sys.stderr)
        sys.exit(1)
    print("panic: runtime error: invalid memory address", file=sys.stderr)
    sys.exit(2)
""")

PROMPT = "--prompt=do the task"


def run(tmp_path, plan):
    """Return (exit code, stdout lines, stderr, the fake agy's calls)."""
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    agy = tmp_path / "agy"
    agy.write_text(f"#!{sys.executable}\n" + FAKE_AGY)
    agy.chmod(0o755)
    home = tmp_path / "home"
    (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text("{}")
    res = subprocess.run(
        [sys.executable, "-I", str(RESUME), "agy", "--", str(agy), "--dangerously-skip-permissions", "--output-format",
         "stream-json", "--model", "gemini-4-carbon", "--effort", "high", PROMPT],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        env={"FAKE_DIR": str(tmp_path), "HOME": str(home), "CLI_RESUME_FIRST_WAIT": "0.05", "PATH": "/usr/bin:/bin"})
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    return res.returncode, res.stdout.splitlines(), res.stderr, calls


def events(stdout):
    return [json.loads(line) for line in stdout]


def test_turn_that_ends_normally_ends_the_run(tmp_path):
    rc, out, _, calls = run(tmp_path, ["ok"])
    assert rc == 0 and len(calls) == 1
    assert [e["event"] for e in events(out)] == ["init", "step_update", "result"]  # output passes through unchanged


def test_usage_limit_waits_for_a_probe_then_resumes_the_conversation(tmp_path):
    rc, out, _, calls = run(tmp_path, ["limit", "limit", "ok", "ok"])
    assert rc == 0 and len(calls) == 4
    probes = calls[1:3]
    assert all(c["argv"] == ["--model", "gemini-4-carbon", "--effort", "high", "--print-timeout", "120s",
                             "--prompt=Reply with OK."] for c in probes)
    assert all(c["home"] != str(tmp_path / "home") for c in probes)  # a separate home: not the agent's conversation
    assert Path(probes[0]["home"], ".gemini/antigravity-cli/antigravity-oauth-token").is_symlink()
    resume = calls[3]["argv"]
    assert resume[:7] == calls[0]["argv"][:7] and resume[7:9] == ["--conversation", "c1"]
    assert resume[9].startswith("--prompt=(Automatic message from the run's launcher) Your session stopped at ")
    assert "because the model's usage limit was reached, and resumed at " in resume[9]
    assert resume[9].endswith("Continue the task.") and len(resume) == 10
    kinds = [e["event"] for e in events(out)]
    assert kinds == ["init", "result", "pretrainbench_pause", "pretrainbench_resume", "init", "step_update", "result"]
    pause, back = events(out)[2], events(out)[3]
    assert pause["reason"] == "limit" and "RESOURCE_EXHAUSTED" in pause["detail"] and back["probes"] == 2


def test_temporary_error_before_the_conversation_starts_again(tmp_path):
    rc, out, _, calls = run(tmp_path, ["early", "ok", "ok"])
    assert rc == 0 and calls[2]["argv"] == calls[0]["argv"]  # the instruction again, not a resume message
    assert events(out)[0]["reason"] == "temporary"


def test_other_errors_end_the_run(tmp_path):
    rc, out, err, calls = run(tmp_path, ["crash"])
    assert rc == 2 and len(calls) == 1 and "panic" in err and [e["event"] for e in events(out)] == ["init"]


def test_repeated_temporary_errors_without_progress_end_the_run(tmp_path):
    rc, _, _, calls = run(tmp_path, ["temporary", "ok"] * 6 + ["ok"])
    assert rc == 1 and len(calls) == 11  # the 6th failure in a row ends it; each before was probed and resumed


def test_usage_limits_are_waited_out_every_time(tmp_path):
    rc, _, _, calls = run(tmp_path, ["step-limit", "ok"] * 7 + ["ok"])
    assert rc == 0 and len(calls) == 15


def test_harbors_run_command_is_wrapped(tmp_path, monkeypatch):
    """Through Harbor's own AntigravityCli.run: the sign-in and cli_resume.py are uploaded, no API key
    reaches the machine, and the agy command goes through cli_resume.py."""
    token = tmp_path / "token"
    token.write_text('{"refresh_token": "1//abcdefgh"}')
    monkeypatch.setenv("AGY_OAUTH_TOKEN_FILE", str(token))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls, uploads = [], []

    class Env:
        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            calls.append((command, env or {}))
            out = "gemini-4-carbon-high\tGemini 4 Carbon (High)\n" if "agy models" in command else ""
            return SimpleNamespace(return_code=0, stdout=out, stderr="")

        async def upload_file(self, source_path, target_path):
            uploads.append((Path(source_path), target_path))

        def __getattr__(self, name):
            async def nothing(*a, **k):
                return SimpleNamespace(return_code=0, stdout="", stderr="")
            return nothing

    agent = antigravity.SubscriptionAntigravity(logs_dir=tmp_path, model_name="google/gemini-4-carbon",
                                                reasoning_effort="high")
    asyncio.run(agent.run("do the task", Env(), SimpleNamespace()))
    assert uploads[0] == (token, "/tmp/agy-token") and (RESUME, "/opt/cli_resume.py") in uploads
    assert "install -m 600 /tmp/agy-token ~/.gemini/antigravity-cli/antigravity-oauth-token" in calls[0][0]
    [(run_cmd, env)] = [c for c in calls if "--prompt=" in c[0]]
    assert "; /opt/venv/bin/python -I /opt/cli_resume.py agy -- $HOME/.local/bin/agy --dangerously-skip-permissions " in run_cmd
    assert "--model gemini-4-carbon --effort high " in run_cmd
    assert "GEMINI_API_KEY" not in env and env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    settings = [c for c, _ in calls if "settings.json" in c]
    assert settings and not any("modelProvider" in c or "customModels" in c for c in settings)


def test_shipped_as_code_alone():
    src = RESUME.read_text()
    assert '"""' not in src and "#" not in src


def test_a_stopped_runs_conversation_is_put_back_and_continued(tmp_path, monkeypatch):
    """launch.py --continue-from: the saved conversation goes where agy keeps its own, and agy gets
    --conversation and the launcher's message instead of the instruction."""
    token = tmp_path / "token"
    token.write_text("{}")
    db = tmp_path / "antigravity-conversation.db"
    db.write_bytes(b"sqlite")
    stream = tmp_path / "antigravity-stream.jsonl"
    stream.write_text("{}")
    monkeypatch.setenv("AGY_OAUTH_TOKEN_FILE", str(token))
    monkeypatch.setenv("PTB_CONTINUE_DB", str(db))
    monkeypatch.setenv("PTB_CONTINUE_CONVERSATION", "cf1181eb-e222-4908-b97a-aeb195e60b20")
    monkeypatch.setenv("PTB_CONTINUE_MESSAGE", "Your session was stopped. Continue the task.")
    calls, uploads = [], []

    class Env:
        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            calls.append(command)
            return SimpleNamespace(return_code=0, stdout="gemini-4-neon-xhigh\tNeon\n" if "agy models" in command else "", stderr="")

        async def upload_file(self, source_path, target_path):
            uploads.append((Path(source_path), target_path))

        def __getattr__(self, name):
            async def nothing(*a, **k):
                return SimpleNamespace(return_code=0, stdout="", stderr="")
            return nothing

    agent = antigravity.SubscriptionAntigravity(logs_dir=tmp_path, model_name="google/gemini-4-neon-xhigh")
    asyncio.run(agent.run("the instruction", Env(), SimpleNamespace()))
    assert (db, "/tmp/agy-conversation") in uploads and len([u for u in uploads if "/tmp/agy-conversation" in u[1]]) == 1
    assert (stream, "/logs/agent/before-the-stop/antigravity-stream.jsonl") in uploads
    [put] = [c for c in calls if "/tmp/agy-conversation$e" in c]
    assert "~/.gemini/antigravity-cli/conversations/cf1181eb-e222-4908-b97a-aeb195e60b20.db$e" in put
    [run_cmd] = [c for c in calls if "--prompt=" in c]
    assert "--conversation cf1181eb-e222-4908-b97a-aeb195e60b20 --prompt='Your session was stopped. Continue the task.' " in run_cmd
    assert "the instruction" not in run_cmd and "/opt/cli_resume.py agy -- " in run_cmd


def test_a_pause_in_a_continued_conversation_names_it_once(tmp_path):
    """The command of a continued run already has --conversation; a resume after a pause must not add a second."""
    (tmp_path / "plan.json").write_text(json.dumps(["limit", "ok", "ok"]))
    agy = tmp_path / "agy"
    agy.write_text(f"#!{sys.executable}\n" + FAKE_AGY)
    agy.chmod(0o755)
    home = tmp_path / "home"
    (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    (home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text("{}")
    import os
    res = subprocess.run(
        [sys.executable, "-I", str(RESUME), "agy", "--", str(agy), "--output-format", "stream-json",
         "--conversation", "c1", "--prompt=continue"],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
        env=dict(os.environ, HOME=str(home), FAKE_DIR=str(tmp_path), CLI_RESUME_FIRST_WAIT="0.1", CLI_RESUME_AFTER_RESET="0"))
    argv = [json.loads(line)["argv"] for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert res.returncode == 0, res.stderr
    assert argv[0].count("--conversation") == 1 and argv[-1].count("--conversation") == 1
    assert argv[-1][argv[-1].index("--conversation") + 1] == "c1" and "Continue the task." in argv[-1][-1]
