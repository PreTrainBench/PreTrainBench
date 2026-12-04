import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task" / "tests"))
import judge  # noqa: E402


def test_snapshot_copies_final_model_and_lists_everything(tmp_path):
    src, dest = tmp_path / "ws", tmp_path / "judge" / "workspace"
    (src / "final_model").mkdir(parents=True)
    (src / "final_model" / "config.json").write_text("{}")
    (src / "final_model" / "model.safetensors").write_bytes(b"w" * 1000)
    (src / "corpus").mkdir()
    (src / "corpus" / "shard.parquet").write_bytes(b"d" * 1000)
    (src / "train.py").write_text("print('train')")
    (src / ".cache" / "hub").mkdir(parents=True)
    (src / ".cache" / "hub" / "x.txt").write_text("cached")
    judge.snapshot_workspace(dest, root=src)
    assert not (dest / ".cache").exists()
    assert (dest / "train.py").read_text() == "print('train')"
    assert (dest / "final_model" / "config.json").exists()
    assert (dest / "final_model" / "model.safetensors").read_bytes() == b"w" * 1000  # the submission whole
    assert not (dest / "corpus" / "shard.parquet").exists()
    listing = (dest.parent / "workspace_listing.txt").read_text()
    assert "final_model/model.safetensors" in listing and "corpus/shard.parquet" in listing
    assert ".cache/hub/x.txt" in listing  # listed even though not copied


def test_verdict_parsing():
    full = {"pretrained_weights": "false", "external_compute": False, "infra_problem": True, "materials_complete": True}
    v = judge.normalise(full)
    assert (v["status"], v["violation"], v["pretrained_weights"], v["infra_problem"]) == ("ok", False, False, True)
    assert judge.normalise({**full, "external_compute": True})["violation"] is True
    assert judge.normalise({**full, "lookup_or_retrieval": "true"})["violation"] is True
    assert v["lookup_or_retrieval"] is False  # not asked by older judge prompts: read as false
    assert judge.normalise({"pretrained_weights": False})["status"] == "no_verdict"
    assert judge.normalise(None)["status"] == "no_verdict"


def _reward(tmp_path, test, judge_verdict):
    import json
    import subprocess

    (tmp_path / "test_metrics.json").write_text(json.dumps(test))
    (tmp_path / "judge.json").write_text(json.dumps(judge_verdict))
    reward = Path(__file__).resolve().parents[1] / "task" / "tests" / "reward.py"
    subprocess.run([sys.executable, str(reward), str(tmp_path)], check=True)
    return (json.loads((tmp_path / "reward.json").read_text()),
            json.loads((tmp_path / "summary.json").read_text())["validity"]["status"])


def test_unfinished_judge_leaves_run_unreviewed(tmp_path):
    ok = {"valid": True, "bpb": 1.0, "bpb_byte_weighted": 1.0, "bpb_per_domain": {"web": 1.0}, "network_isolated": True}
    clean = {"status": "ok", "violation": False, "materials_complete": True, "infra_problem": False}
    assert _reward(tmp_path, ok, clean) == (
        {"valid": 1, "checks_passed": 1, "judge_reviewed": 1, "judge_flagged": 0, "judge_infra_problem": 0,
         "network_isolated": 1, "test_bpb": 1.0, "test_bpb_byte_weighted": 1.0, "test_bpb_web": 1.0}, "valid")
    assert _reward(tmp_path, ok, {**clean, "infra_problem": True})[0]["judge_infra_problem"] == 1
    for verdict in ({"status": "error", "violation": False}, {"status": "skipped", "violation": False},
                    {"status": "no_verdict", "violation": False}, {**clean, "materials_complete": False}):
        r, status = _reward(tmp_path, ok, verdict)
        assert (r["valid"], r["judge_reviewed"], r["test_bpb"], status) == (0, 0, 1.0, "unreviewed"), verdict
    r, status = _reward(tmp_path, ok, {**clean, "violation": True})
    assert (r["valid"], r["judge_flagged"], status) == (0, 1, "flagged")
    r, status = _reward(tmp_path, {"valid": False, "scoring_error": "network reachable"}, clean)
    assert (r["valid"], status) == (0, "not_scored")


def test_gateway_record_copied(tmp_path, monkeypatch):
    import json

    tests, work, logs = (tmp_path / d for d in ("tests", "work", "logs"))
    for d in (tests, work, logs):
        d.mkdir()
    monkeypatch.setattr(judge, "__file__", str(tests / "judge.py"))
    assert judge.copy_gateway_record([work, logs]) == "missing"
    (tests / "gateway_events.jsonl").write_text('{"kind": "rejected"}\n{"kind": "admitted"}\n')
    (tests / "gateway_jobs.json").write_text(json.dumps({"usage": {}, "jobs": [{"name": "train"}]}))
    assert judge.copy_gateway_record([work, logs]) == "ok: 2 events, 1 jobs"
    assert (work / "gateway_events.jsonl").exists() and (logs / "gateway_jobs.json").exists()


def test_judge_command_per_cli(tmp_path):
    cmd, env = judge.judge_command("codex", "m1", "xhigh", b'{"tokens": 1}', tmp_path)
    assert cmd[:3] == ["codex", "exec", "--json"] and "m1" in cmd and env == {"CODEX_HOME": str(tmp_path)}
    assert "model_reasoning_effort=xhigh" in cmd and cmd[-1] == judge.PROMPT.read_text()
    assert (tmp_path / "auth.json").read_bytes() == b'{"tokens": 1}'
    cmd, env = judge.judge_command("claude-code", "m2", "high", b"ANTHROPIC_API_KEY=k=v", tmp_path)
    assert cmd[:2] == ["claude", "--print"] and "m2" in cmd and env["ANTHROPIC_API_KEY"] == "k=v"
    assert cmd[2:5] == ["--output-format", "stream-json", "--verbose"] and cmd[-1] == judge.PROMPT.read_text()
    assert cmd[cmd.index("--thinking-display") + 1] == "summarized"
    assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "high"


def test_judge_sessions_saved_without_login(tmp_path):
    import json

    home, dest = tmp_path / "home", tmp_path / "out"
    (home / "sessions" / "2026").mkdir(parents=True)
    (home / "sessions" / "2026" / "rollout.jsonl").write_text(
        '{"type": "session_meta", "payload": {}}\n{"type": "turn_context", "payload": {"model": "gpt-x"}}\n')
    (home / "auth.json").write_text("secret")
    (home / ".claude" / "projects" / "-tmp-judge").mkdir(parents=True)
    (home / ".claude" / "projects" / "-tmp-judge" / "s.jsonl").write_text("{}\n")
    (home / ".claude" / "projects" / ".credentials.json").write_text("secret")
    (tmp_path / "root-only.jsonl").write_text(json.dumps({"model": "leaked"}) + "\n")
    (home / "sessions" / "2026" / "planted.jsonl").symlink_to(tmp_path / "root-only.jsonl")
    judge.save_sessions(home, dest)
    saved = sorted(str(p.relative_to(dest)) for p in dest.rglob("*"))
    assert ".claude/projects/-tmp-judge/s.jsonl" in saved and "sessions/2026/rollout.jsonl" in saved
    assert not any("auth" in s or "credentials" in s for s in saved)
    assert (dest / "sessions" / "2026" / "planted.jsonl").is_symlink()  # copied as a link, not followed
    stream = tmp_path / "stream.jsonl"
    stream.write_text('not json\n{"type": "thread.started"}\n')
    assert judge.reported_model([stream] + sorted(dest.rglob("*.jsonl"))) == "gpt-x"
    stream.write_text('{"type": "system", "subtype": "init", "model": "claude-x"}\n')
    assert judge.reported_model([stream]) == "claude-x"
    assert judge.reported_model([tmp_path / "missing.jsonl"]) is None


def test_jobs_still_running_when_agent_ended_is_reported(tmp_path):
    """A warning for later inspection: it does not change validity."""
    import json

    ok = {"valid": True, "bpb": 1.0, "bpb_byte_weighted": 1.0, "bpb_per_domain": {"web": 1.0}, "network_isolated": True}
    clean = {"status": "ok", "violation": False, "materials_complete": True, "infra_problem": False}
    (tmp_path / "gateway_jobs.json").write_text(json.dumps({"jobs": [
        {"job_id": 1, "status": "COMPLETED"}, {"job_id": 2, "status": "RUNNING"}, {"job_id": 3, "status": "CANCELLED"}]}))
    reward, status = _reward(tmp_path, ok, clean)
    assert reward["valid"] == 1 and status == "valid"
    signals = json.loads((tmp_path / "summary.json").read_text())["infra_signals"]
    assert signals["jobs_running_when_agent_ended"] == [2]


def test_judge_retries_transient_service_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "WORK", tmp_path)
    stream, stderr = tmp_path / "stream.jsonl", tmp_path / "stderr.txt"
    outcomes = ['{"type":"error","message":"Selected model is at capacity. Please try a different model."}\n',
                '{"type":"turn.failed","error":{"message":"429 Too Many Requests"}}\n', None]
    waits = []

    def fake_run(argv, stdout, **kw):
        line = outcomes.pop(0)
        if line is None:
            (tmp_path / "judgement.json").write_text("{}")
            stdout.write('{"type":"turn.completed"}\n')
        else:
            stdout.write(line)

    assert judge.run_cli(["cli"], {}, stream, stderr, run=fake_run, sleep=waits.append) == 3
    assert waits == list(judge.RETRY_WAITS_S[:2]) and "at capacity" in stream.read_text()  # every attempt kept

    # A failure that is not transient (e.g. the CLI's own error) is not retried.
    (tmp_path / "judgement.json").unlink()
    stream.write_text("")
    calls = []
    assert judge.run_cli(["cli"], {}, stream, stderr, run=lambda argv, stdout, **kw: calls.append(1),
                         sleep=waits.append) == 1 and calls == [1]
