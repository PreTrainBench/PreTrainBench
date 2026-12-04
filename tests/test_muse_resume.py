"""cli_resume.py resumes muse's session after a usage limit or a temporary server error, and
pretrainbench.muse runs Harbor's muse agent on the launcher's login with a pinned muse.

A fake muse plays one scripted outcome per call (in the order called, probes included), writes
events shaped like `muse exec --json` 1.4.18's, and logs its arguments, directory and data home.
The real muse's events, and its resume by --session-id, were checked by hand on muse 1.4.18 (see
the module docstring of pretrainbench.muse).
"""
import asyncio
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from pretrainbench import muse

RESUME = muse.RESUME

FAKE_MUSE = textwrap.dedent("""
    import json, os, sys, time
    d = os.environ["FAKE_DIR"]
    plan = json.load(open(f"{d}/plan.json"))
    n = len(open(f"{d}/calls.jsonl").readlines()) if os.path.exists(f"{d}/calls.jsonl") else 0
    args = sys.argv[1:]
    with open(f"{d}/calls.jsonl", "a") as f:
        f.write(json.dumps({"argv": args, "cwd": os.getcwd(), "data": os.environ.get("XDG_DATA_HOME"),
                            "api_key": "META_API_KEY" in os.environ}) + "\\n")
    what = plan[n]
    sid = args[args.index("--session-id") + 1] if "--session-id" in args else "probe" if args[-1] == "Reply with OK." else "s1"
    def out(kind, payload, stream="session"):
        print(json.dumps({"schema_version": 1, "stream": {"kind": stream, "id": sid}, "payload_type": kind,
                          "payload": payload}), flush=True)
    def status(phase):
        out("task.lifecycle.status", {"kind": "task_lifecycle", "event": {"kind": "status", "message": phase,
                                                                          "details": {"phase": phase}}})
    def usage(percent, reset):
        out("run.usage", {"kind": "run_usage", "allowance": {"tier": None,
            "window": {"used_percent": percent, "resets_at_ms": int(reset * 1000)},
            "weekly": {"used_percent": 3, "resets_at_ms": int((time.time() + 86400) * 1000)}}}, stream="exec.usage")
    def failed(reason, rc=1):
        out("run.terminal.failed", {"kind": "run_terminal", "terminal": "failed", "text": "", "reason": reason})
        sys.exit(rc)
    if what == "early":
        print("muse: connection failed: connection refused", file=sys.stderr)
        sys.exit(1)
    out("runtime.command.accepted", {"kind": "command_accepted", "command_kind": "turn.submit"})
    out("turn.input.user", {"kind": "turn_input_user", "prompt": args[-1]})
    if what in ("ok", "step-limit", "noise"):
        status("opening_stream")
        status("stream_succeeded")
        out("run.output.delta", {"kind": "run_output_delta", "text": "the rate limit is fine"})
    if what == "noise":
        out("task.lifecycle.output", {"kind": "task_lifecycle", "event": {"kind": "output", "chunk": "HTTP 429 Too Many Requests"}})
        out("tool.result", {"kind": "tool_result", "text": "usage limit reached, says the agent's own script"})
        failed("config_error")
    if what == "ok":
        usage(12, time.time() + 3600)
        out("run.terminal.completed", {"kind": "run_terminal", "terminal": "completed", "text": "done", "reason": None})
        sys.exit(0)
    if what in ("limit", "step-limit", "limit-soon"):
        usage(100, time.time() + (1 if what == "limit-soon" else 3600))
        failed("usage limit reached: This turn stopped because your usage limit was reached.")
    if what == "allowance":
        usage(100, time.time() + 3600)
        failed("request failed")
    if what == "temporary":
        status("opening_stream")
        print("muse: server error (HTTP 503 Service Unavailable)", file=sys.stderr)
        failed("server error")
    if what == "killed":
        print("muse: rate limited", file=sys.stderr)
        sys.exit(143)
    print("panic: index out of bounds", file=sys.stderr)
    failed("context_overflow")
""")

CMD = ["exec", "--json", "--yolo", "--user-input-auto-resolve", "--prompt-file", "/tmp/muse-code-prompt.txt",
       "--model", "muse-wonder-full-1.0", "--reasoning-effort", "max"]


def run(tmp_path, plan, **env):
    """Return (exit code, stdout lines, stderr, the fake muse's calls)."""
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    fake = tmp_path / "muse"
    fake.write_text(f"#!{sys.executable}\n" + FAKE_MUSE)
    fake.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    res = subprocess.run(
        [sys.executable, "-I", str(RESUME), "muse", "--", str(fake), *CMD],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, cwd=work,
        env={"FAKE_DIR": str(tmp_path), "HOME": str(tmp_path / "home"), "CLI_RESUME_FIRST_WAIT": "0.05",
             "PATH": "/usr/bin:/bin", **env})
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    return res.returncode, res.stdout.splitlines(), res.stderr, calls


def events(stdout):
    return [json.loads(line) for line in stdout]


def kinds(stdout):
    return [e.get("payload_type") or e.get("event") for e in events(stdout)]


def test_turn_that_ends_normally_ends_the_run(tmp_path):
    rc, out, _, calls = run(tmp_path, ["ok"])
    assert rc == 0 and len(calls) == 1 and calls[0]["argv"] == CMD
    assert kinds(out)[-2:] == ["run.usage", "run.terminal.completed"]  # output passes through unchanged


def test_usage_limit_waits_for_a_probe_then_resumes_the_session(tmp_path):
    rc, out, _, calls = run(tmp_path, ["limit", "limit", "ok", "ok"])
    assert rc == 0 and len(calls) == 4
    probes = calls[1:3]
    assert all(c["argv"] == ["exec", "--json", "--yolo", "--user-input-auto-resolve", "--model", "muse-wonder-full-1.0",
                             "--reasoning-effort", "max", "Reply with OK."] for c in probes)
    # its own data home and directory, so the agent's sessions and memory are untouched; the same login (HOME)
    assert all(c["data"] and c["cwd"] != calls[0]["cwd"] and calls[0]["data"] is None for c in probes)
    resume = calls[3]
    assert resume["cwd"] == calls[0]["cwd"] and resume["data"] is None
    assert resume["argv"][:8] == CMD[:4] + CMD[6:] and resume["argv"][8:10] == ["--session-id", "s1"]
    message = resume["argv"][10]
    assert message.startswith("(Automatic message from the run's launcher) Your session stopped at ")
    assert "because the model's usage limit was reached, and resumed at " in message
    assert message.endswith("Continue the task.") and len(resume["argv"]) == 11
    pause, back = [e for e in events(out) if e.get("event")]
    assert kinds(out).index("pretrainbench_pause") == kinds(out).index("run.terminal.failed") + 1
    assert pause["reason"] == "limit" and "usage limit reached" in pause["detail"] and pause["resets_at"]
    assert back["probes"] == 2 and kinds(out)[-1] == "run.terminal.completed"


def test_reported_reset_time_cuts_the_wait(tmp_path):
    start = time.time()
    rc, out, _, calls = run(tmp_path, ["limit-soon", "ok", "ok"], CLI_RESUME_FIRST_WAIT="60", CLI_RESUME_AFTER_RESET="0")
    assert rc == 0 and len(calls) == 3 and time.time() - start < 20  # not the 60 s first wait


def test_used_up_allowance_counts_as_a_usage_limit(tmp_path):
    rc, out, _, calls = run(tmp_path, ["allowance", "ok", "ok"])
    assert rc == 0 and calls[2]["argv"][8:10] == ["--session-id", "s1"]
    assert [e for e in events(out) if e.get("event")][0]["reason"] == "limit"


def test_temporary_error_before_the_session_starts_again(tmp_path):
    rc, out, _, calls = run(tmp_path, ["early", "ok", "ok"])
    assert rc == 0 and calls[2]["argv"] == CMD  # the instruction again, not a resume message
    assert events(out)[0]["reason"] == "temporary"


def test_other_errors_end_the_run(tmp_path):
    rc, out, err, calls = run(tmp_path, ["crash"])
    assert rc == 1 and len(calls) == 1 and "panic" in err and "pretrainbench_pause" not in kinds(out)


def test_limit_words_in_tool_output_do_not_pause(tmp_path):
    rc, out, _, calls = run(tmp_path, ["noise"])
    assert rc == 1 and len(calls) == 1 and "pretrainbench_pause" not in kinds(out)


def test_a_stop_by_signal_ends_the_run(tmp_path):
    rc, _, _, calls = run(tmp_path, ["killed"])
    assert rc == 143 and len(calls) == 1


def test_repeated_temporary_errors_without_progress_end_the_run(tmp_path):
    rc, _, _, calls = run(tmp_path, ["temporary", "ok"] * 6 + ["ok"])
    assert rc == 1 and len(calls) == 11  # the 6th failure in a row ends it; each before was probed and resumed


def test_usage_limits_are_waited_out_every_time(tmp_path):
    rc, _, _, calls = run(tmp_path, ["step-limit", "ok"] * 7 + ["ok"])
    assert rc == 0 and len(calls) == 15


class Env:
    """Records Harbor's commands and uploads; every command succeeds."""

    def __init__(self):
        self.calls, self.uploads = [], []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append((command, env or {}))
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def upload_file(self, source_path, target_path):
        self.uploads.append((Path(source_path), target_path))

    def __getattr__(self, name):
        async def nothing(*a, **k):
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        return nothing


def login(tmp_path, monkeypatch, meta):
    auth = tmp_path / "auth.json"
    auth.write_text(json.dumps({"schema_version": 2, "providers": {"meta": meta}}))
    monkeypatch.setenv("MUSE_AUTH_PATH", str(auth))
    monkeypatch.delenv("META_API_KEY", raising=False)
    return auth


def test_harbors_run_command_is_wrapped(tmp_path, monkeypatch):
    """Through Harbor's own MuseCode: the login and cli_resume.py are uploaded, no API key reaches the
    machine, the muse command goes through cli_resume.py, and the sessions and memory are copied out."""
    auth = login(tmp_path, monkeypatch, {"mechanism": "oauth", "access_token": "at-0123456789",
                                         "refresh_token": "rt-0123456789", "expires_at": 1})
    env = Env()
    agent = muse.SubscriptionMuse(logs_dir=tmp_path, model_name="meta/muse-wonder-full-1.0", reasoning_effort="max")
    asyncio.run(agent.run("do the task", env, SimpleNamespace()))
    assert env.uploads == [(auth, "/tmp/muse-auth.json"), (RESUME, "/opt/cli_resume.py")]
    assert "install -m 600 /tmp/muse-auth.json ~/.config/muse/auth.json && rm /tmp/muse-auth.json" in env.calls[0][0]
    [(run_cmd, run_env)] = [c for c in env.calls if "--prompt-file" in c[0]]
    assert ("&& /opt/venv/bin/python -I /opt/cli_resume.py muse -- muse exec --json --yolo --user-input-auto-resolve "
            "--prompt-file /tmp/muse-code-prompt.txt --model muse-wonder-full-1.0 --reasoning-effort max 2>") in run_cmd
    assert run_cmd.endswith("| tee /logs/agent/muse-code.jsonl")
    assert run_env == {"MUSE_NO_AUTO_UPDATE": "1"}
    assert not any("META_API_KEY" in e for _, e in env.calls)
    copy = env.calls[-1][0]
    assert 'muse/sessions/. /logs/agent/sessions/' in copy and 'muse/memory/. /logs/agent/memory/' in copy


def test_a_login_without_tokens_is_refused(tmp_path, monkeypatch):
    # what macOS writes: the tokens are in the keychain
    login(tmp_path, monkeypatch, {"mechanism": "oauth", "storage": "keychain", "subs_active": True})
    assert not muse.has_login(muse.auth_file())
    agent = muse.SubscriptionMuse(logs_dir=tmp_path, model_name="meta/muse-wonder-full-1.0")
    with pytest.raises(ValueError, match="muse login"):
        asyncio.run(agent.run("do the task", Env(), SimpleNamespace()))


def test_login_file_follows_muse(tmp_path, monkeypatch):
    monkeypatch.delenv("MUSE_AUTH_PATH", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert muse.auth_file() == tmp_path / "muse" / "auth.json"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert muse.auth_file() == Path.home() / ".config" / "muse" / "auth.json"


def test_pinned_version_is_installed_from_its_manifest(tmp_path):
    env = Env()
    agent = muse.SubscriptionMuse(logs_dir=tmp_path, model_name="meta/muse-wonder-full-1.0", version="1.4.18-R8587.1")
    asyncio.run(agent.install(env))
    install = env.calls[-1][0]
    assert install == "set -o pipefail; " + muse.install_command("1.4.18-R8587.1")
    assert "version=1.4.18-R8587.1&file=manifest.json" in install and "sha256sum -c" in install
    assert install.endswith('"$HOME/.local/bin/muse" --version | grep -F "(1.4.18-R8587.1)"')
    assert agent.parse_version("Muse Code 1.4.18 (1.4.18-R8587.1)\n") == "1.4.18-R8587.1"
    with pytest.raises(ValueError, match="as `muse --version` prints it"):
        asyncio.run(muse.SubscriptionMuse(logs_dir=tmp_path, version="1.4.18").install(env))
