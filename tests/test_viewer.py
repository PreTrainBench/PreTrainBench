"""viewer/build.py turns run directories into the viewer's JSON (synthetic runs, no real data)."""

import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("viewer_build", Path(__file__).parents[1] / "viewer" / "build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)

T0 = 1_791_000_000.0  # gateway clock start of the synthetic runs


def iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def jsonl(path: Path, rows) -> None:
    write(path, "".join(json.dumps(r) + "\n" for r in rows))


def finished_run(runs: Path, run_id: str = "pilot-a") -> Path:
    """A finished codex run: manifest with outcome, ATIF trajectory, verifier results, gateway
    report with a multi-node job and a failed one, one rejected request, GPU samples."""
    d = runs / run_id
    write(d / "manifest.json", {
        "run_id": run_id, "experiment": "sweep1", "created_at": iso(T0 - 300),
        "settings": {"harness": "codex", "harness_version": "0.160.0", "model": "openai/gpt-x", "reasoning_effort": "high",
                     "total_hours": 2, "gpu_hours": 4, "max_gpus": 8, "gpu_type": "H100!", "judge": "auto",
                     "judge_model": "gpt-judge"},
        "fixed": {"interface": "gpu"},
        "outcome": {"status": "valid", "reasons": [], "test_bpb": 1.25, "trial_error": None},
    })
    trial = d / "harbor" / run_id / "task__abc"
    write(trial / "result.json", {
        "agent_info": {"name": "codex", "version": "0.160.0"},
        "agent_result": {"n_input_tokens": 1000, "n_cache_tokens": 800, "n_output_tokens": 50, "cost_usd": 0.42},
        "started_at": iso(T0 - 60), "finished_at": iso(T0 + 7300),
        "agent_execution": {"started_at": iso(T0 + 1), "finished_at": iso(T0 + 7200)},
    })
    write(trial / "agent" / "trajectory.json", {
        "schema_version": "ATIF-v1.7", "session_id": "sess-1",
        "agent": {"name": "codex", "version": "0.160.0", "model_name": "gpt-x", "extra": {"cwd": "/root"}},
        "steps": [
            {"step_id": 1, "timestamp": iso(T0 + 2), "source": "system", "message": "<skills>...</skills>"},
            {"step_id": 2, "timestamp": iso(T0 + 2), "source": "user", "message": "Pretrain a model."},
            {"step_id": 3, "timestamp": iso(T0 + 5), "source": "agent", "model_name": "gpt-x",
             "message": "Looking around.", "reasoning_content": "Check the budget first.",
             "tool_calls": [{"tool_call_id": "call_1", "function_name": "exec", "arguments": {"input": "ls /workspace"}}],
             "observation": {"results": [{"source_call_id": "call_1", "content": str([
                 {"type": "input_text", "text": "Script completed\n"},
                 {"type": "input_text", "text": json.dumps({"exit_code": 0, "output": "evaluate.py\n"})}])}]},
             "metrics": {"prompt_tokens": 500, "completion_tokens": 20, "cached_tokens": 400, "cost_usd": 0.2}},
        ],
        "final_metrics": {"total_prompt_tokens": 1000, "total_completion_tokens": 50, "total_cached_tokens": 800,
                          "total_cost_usd": 0.42, "extra": {"reasoning_output_tokens": 30}},
    })
    test = {"valid": True, "checks": {"causal": True, "deterministic": True}, "reasons": [], "bpb": 1.25,
            "bpb_byte_weighted": 1.3, "bpb_per_domain": {"web": 1.2, "code": 0.9}, "params": 1_000_000,
            "context_length": 1024, "model_dir": "/workspace/final_model", "data": "/tests/test.jsonl"}
    write(trial / "verifier" / "test_metrics.json", test)
    judge = {"status": "ok", "violation": False, "pretrained_weights": False, "external_compute": False,
             "infra_problem": True, "materials_complete": True, "justification_infra": "job 1003 failed to start"}
    write(trial / "verifier" / "judge.json", judge)
    write(trial / "verifier" / "judge_stdout.txt", "verdict written\n")
    write(trial / "verifier" / "summary.json", {"validity": {"status": "valid", "valid": True}, "metrics": {"test": test}})
    job = {"image": {}, "env": {}, "workdir": "/workspace", "flags": [], "error": None, "terminated_by": None}
    write(d / "gateway_report.json", {
        "run": {"run_id": run_id, "gpu_type": "H100!", "budget_gpu_hours": 4.0, "max_gpus": 8, "wallclock_hours": 2,
                "created_at": T0 - 100, "started_at": T0, "deadline": T0 + 7200, "finished_at": T0 + 7200,
                "closed_at": T0 + 7300, "rejections": 1},
        "usage": {"used_gpu_hours": 2.5, "budget_gpu_hours": 4.0},
        "jobs": [
            job | {"job_id": 1001, "name": "train", "gpus": 4, "nodes": 2, "timeout_s": 3600, "status": "COMPLETED",
                   "submitted_at": T0 + 10, "started_at": T0 + 400, "ended_at": T0 + 1400, "returncode": 0,
                   "reserved_gpu_hours": 8.0, "charged_gpu_hours": 2.2, "command": ["bash", "-lc", "python train.py"]},
            job | {"job_id": 1002, "name": "eval", "gpus": 1, "timeout_s": 600, "status": "FAILED",
                   "submitted_at": T0 + 1500, "started_at": T0 + 1501, "ended_at": T0 + 1600, "returncode": 1,
                   "reserved_gpu_hours": 0.2, "charged_gpu_hours": 0.03, "command": ["python", "eval.py"]},
            job | {"job_id": 1003, "name": "probe", "gpus": 1, "timeout_s": 600, "status": "ERROR",
                   "submitted_at": T0 + 1700, "started_at": None, "ended_at": T0 + 1702, "returncode": None,
                   "reserved_gpu_hours": 0.2, "charged_gpu_hours": 0.0, "error": "SandboxError: no capacity"},
            job | {"job_id": 1004, "name": "final", "gpus": 1, "timeout_s": 900, "status": "CANCELLED",
                   "submitted_at": T0 + 6000, "started_at": T0 + 6001, "ended_at": T0 + 7200, "returncode": 137,
                   "reserved_gpu_hours": 0.25, "charged_gpu_hours": 0.25, "terminated_by": "close"},
        ],
    })
    jsonl(d / "gateway_events.jsonl", [
        {"t": T0 - 100, "kind": "open", "max_gpus": 8, "budget_gpu_hours": 4.0},
        {"t": T0, "kind": "start", "deadline": T0 + 7200},
        {"t": T0 + 10, "kind": "admitted", "job_id": 1001, "request": {"gpus": 4, "nodes": 2, "name": "train", "timeout_s": 3600}},
        {"t": T0 + 20, "kind": "exec", "job_id": 1001, "command": "nvidia-smi"},
        {"t": T0 + 30, "kind": "rejected", "request": {"gpus": 2, "nodes": 1, "name": "extra", "timeout_s": 3600},
         "reason": "requested 2 GPUs but 8 of the 8-GPU concurrency limit are in use; 0 available now"},
        {"t": T0 + 600, "kind": "volume", "bytes": 12345},
    ])
    jsonl(d / "gpu_metrics.jsonl", [
        {"ts": iso(T0 + 500 + i), "job_id": 1001, "node": n, "gpu": g, "util_pct": 80 + 10 * (i % 2),
         "mem_used_mib": 40000 + g, "power_w": 500, "temp_c": 60}
        for i in range(2) for n in range(2) for g in range(4)
    ])
    return d


def test_finished_run(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "data"
    finished_run(runs)
    (runs / "notes").mkdir()  # not a run: skipped
    index = build.build(runs, out, quiet=True)
    assert [r["run_id"] for r in index["runs"]] == ["pilot-a"]
    row = index["runs"][0]
    assert row["status"] == "valid" and not row["live"] and row["test_bpb"] == 1.25
    assert row["harness"] == "codex" and row["model"] == "openai/gpt-x" and row["gpu_type"] == "H100"
    assert row["gpu_hours_used"] == 2.5 and row["gpu_hours_budget"] == 4.0
    assert row["n_jobs"] == 4 and row["n_rejected"] == 1
    assert row["total_cost_usd"] == 0.42 and row["tokens"]["cache_read_input_tokens"] == 800
    assert row["tokens"]["reasoning_output_tokens"] == 30
    assert row["judge"]["status"] == "ok" and row["checks_passed"] is True
    assert row["has_gpu_metrics"] and row["duration_s"] == pytest.approx(7199, abs=2)

    rec = json.loads((out / "pilot-a.json").read_text())
    assert set(rec) >= {"index_row", "meta", "summary", "sessions", "events", "metrics", "validity", "judgements",
                        "judge", "gateway", "gpu_metrics", "timeline"}
    types = [(e["type"], e.get("subtype")) for e in rec["events"]]
    assert types == [("system", "init"), ("system", "prompt"), ("user", None), ("assistant", None), ("user", None)]
    blocks = rec["events"][3]["blocks"]
    assert [b["type"] for b in blocks] == ["thinking", "text", "tool_use"]
    assert blocks[2] == {"type": "tool_use", "id": "call_1", "name": "exec", "input": {"input": "ls /workspace"}}
    result = rec["events"][4]["blocks"][0]
    assert result["tool_use_id"] == "call_1" and result["content"] == "Script completed\nevaluate.py"
    assert rec["sessions"][0]["session_id"] == "sess-1" and rec["timeline"]["t_start"] == T0
    assert rec["metrics"]["test"]["bpb_per_domain"] == {"web": 1.2, "code": 0.9}
    assert "model_dir" not in rec["metrics"]["test"]
    assert rec["judge"] == {"format": "text", "stdout": "verdict written\n", "truncated": False}

    gw = rec["gateway"]
    jobs = {j["job_id"]: j for j in gw["jobs"]}
    assert jobs[1001]["total_gpus"] == 8 and jobs[1001]["nodes"] == 2 and jobs[1001]["command"] == "python train.py"
    assert jobs[1002]["failed"] and jobs[1002]["end_reason"] == "exited with code 1"
    assert jobs[1003]["failed"] and jobs[1003]["end_reason"].startswith("could not start: SandboxError")
    assert jobs[1004]["end_reason"] == "stopped when the agent's session ended" and not jobs[1004]["failed"]
    assert gw["rejections"] == [{"t": T0 + 30, "name": "extra", "gpus": 2, "nodes": 1, "total_gpus": 2, "timeout_s": 3600,
                                 "reason": "requested 2 GPUs but 8 of the 8-GPU concurrency limit are in use; 0 available now"}]
    assert gw["run"]["max_gpus"] == 8 and gw["run"]["deadline"] == T0 + 7200
    assert gw["event_counts"]["exec"] == 1 and not any(e["kind"] in ("exec", "volume") for e in gw["events"])
    assert gw["volume"] == [[T0 + 600, 12345]]
    util = rec["gpu_metrics"]["by_job"]["1001"]
    assert util["samples"] == 16 and util["gpus_seen"] == 8 and util["mean_util_pct"] == 85.0
    assert util["max_mem_used_mib"] == 40003


def test_live_claude_run_from_stream(tmp_path):
    """No outcome or gateway report yet: the trace comes from agent_stream.jsonl and the jobs
    from the gateway's event log."""
    runs, out = tmp_path / "runs", tmp_path / "data"
    d = runs / "live-1"
    write(d / "manifest.json", {"run_id": "live-1", "settings": {"harness": "claude-code", "model": "anthropic/claude-x",
                                                                  "total_hours": 1, "gpu_hours": 2, "max_gpus": 4}})
    now = time.time()
    lines = [
        {"type": "system", "subtype": "init", "session_id": "s1", "model": "claude-x", "cwd": "/root",
         "tools": ["Bash"], "claude_code_version": "2.1.0", "permissionMode": "bypassPermissions"},
        {"type": "assistant", "message": {"id": "m1", "model": "claude-x", "content": [
            {"type": "thinking", "thinking": "plan"}, {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "gpu submit"}}],
            "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "x" * 20000}]}},
    ]
    write(d / "agent_stream.jsonl", "".join(f"[{iso(now - 100 + i)}] {json.dumps(l)}\n" for i, l in enumerate(lines))
          + '[2026-10-05T00:00:00Z] {"type": "assist')  # half-written last line
    jsonl(d / "gateway_events.jsonl", [
        {"t": now - 200, "kind": "open", "max_gpus": 4, "budget_gpu_hours": 2},
        {"t": now - 150, "kind": "start", "deadline": now + 3450},
        {"t": now - 90, "kind": "admitted", "job_id": 1001, "request": {"gpus": 2, "name": "train", "timeout_s": 600},
         "timeout_s": 600, "reserved_gpu_hours": 0.33},
        {"t": now - 89, "kind": "created", "job_id": 1001, "sandbox_id": "sb-1"},
        {"t": now - 80, "kind": "admitted", "job_id": 1002, "request": {"gpus": 2, "nodes": 2, "name": "mn"}},
        {"t": now - 79, "kind": "created", "job_id": 1002, "sandbox_id": "fc-1"},  # multi-node: waits for machines
    ])
    row = build.build(runs, out, quiet=True)["runs"][0]
    assert row["live"] and row["status"] == "running" and row["test_bpb"] is None
    assert row["trace_format"] == "claude_code" and row["num_turns"] == 1
    assert row["tokens"]["input_tokens"] == 100 and row["tokens"]["output_tokens"] == 5
    rec = json.loads((out / "live-1.json").read_text())
    assert rec["meta"]["trace_source"] == "agent_stream.jsonl"
    assert [e["type"] for e in rec["events"]] == ["system", "assistant", "user"]
    assert rec["events"][1]["ts"].endswith("Z") and rec["sessions"][0]["harness_version"] == "2.1.0"
    tr = rec["events"][2]["blocks"][0]
    assert tr["content_truncated"] and tr["content_full_len"] == 20000 and len(tr["content"]) == build.OUTPUT_LIMIT
    jobs = {j["job_id"]: j for j in rec["gateway"]["jobs"]}
    assert jobs[1001]["status"] == "RUNNING" and jobs[1001]["started_at"] == pytest.approx(now - 89)
    assert jobs[1002]["status"] == "PENDING" and jobs[1002]["started_at"] is None and jobs[1002]["total_gpus"] == 4
    # No report yet: the running job's time so far (the waiting multi-node job is not charged).
    assert rec["gateway"]["used_gpu_hours"] == pytest.approx(2 * 89 / 3600, abs=1e-3)
    assert not rec["gateway"]["has_report"]


def test_codex_stream_and_open_items(tmp_path):
    lines = [(iso(T0), {"type": "thread.started", "thread_id": "th1"}),
             (iso(T0 + 1), {"type": "turn.started"}),
             (iso(T0 + 2), {"type": "item.completed", "item": {"id": "i0", "type": "agent_message", "text": "hi"}}),
             (iso(T0 + 3), {"type": "item.started", "item": {"id": "i1", "type": "command_execution", "command": "train",
                                                             "aggregated_output": "", "status": "in_progress"}}),
             (iso(T0 + 4), {"type": "turn.completed", "usage": {"input_tokens": 7, "cached_input_tokens": 3, "output_tokens": 2}})]
    events, sessions, usage = build.from_codex_stream(lines)
    assert [(e["type"], e.get("subtype"), e.get("phase")) for e in events] == [
        ("system", "init", None), ("codex_item", "agent_message", "completed"), ("codex_item", "command_execution", "started")]
    assert sessions[0]["session_id"] == "th1"
    assert usage == {"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 3, "reasoning_output_tokens": None}


def test_old_config_run_goes_stale(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "data"
    d = runs / "old-1"
    write(d / "config.json", {"agent": "codex", "model": "openai/gpt-x", "hours": 1.0, "gpu_hours": 1.5, "max_gpus": 4,
                              "gpu_type": "H100!"})
    write(d / "task" / "task.toml", "ignored")  # rendered task: not a source of the run's data
    old = time.time() - 3600 - build.LIVE_GRACE_S - 60  # past its 1 h limit plus the grace period
    for p in d.rglob("*"):
        os.utime(p, (old, old))
    row = build.build(runs, out, quiet=True)["runs"][0]
    assert row["harness"] == "codex" and row["time_budget_h"] == 1.0 and row["gpu_hours_budget"] == 1.5
    assert row["status"] == "incomplete" and not row["live"] and row["n_jobs"] == 0
    assert not (out / "old-1.workspace.json").exists()


@pytest.mark.parametrize("hours_ago, live", [(2, True), (4.5, False)])
def test_quiet_run_stays_live_until_its_limit_plus_grace(tmp_path, hours_ago, live):
    """Runs write little while going: no file changes for hours is still live, until the
    run's wall-clock limit plus the grace period has passed since launch."""
    runs, out = tmp_path / "runs", tmp_path / "data"
    d = runs / "quiet"
    launched = time.time() - hours_ago * 3600
    write(d / "manifest.json", {"run_id": "quiet", "created_at": iso(launched),
                                "settings": {"harness": "codex", "total_hours": 1}})
    os.utime(d / "manifest.json", (launched, launched))
    row = build.build(runs, out, quiet=True)["runs"][0]
    assert row["live"] is live and row["status"] == ("running" if live else "incomplete")


def test_workspace_symlinks_are_not_followed(tmp_path):
    runs, out = tmp_path / "runs", tmp_path / "data"
    d = finished_run(runs, "ws")
    write(tmp_path / "secret.env", "TOKEN=hunter2")
    write(tmp_path / "outside" / "key.txt", "PRIVATE")
    write(d / "workspace" / "NOTES.md", "# notes")
    (d / "workspace" / "notes.txt").symlink_to(tmp_path / "secret.env")
    (d / "workspace" / "linked_dir").symlink_to(tmp_path / "outside", target_is_directory=True)
    build.build(runs, out, quiet=True)
    text = (out / "ws.workspace.json").read_text()
    assert "hunter2" not in text and "PRIVATE" not in text
    files = {f["path"]: f for f in json.loads(text)["files"]}
    assert files["NOTES.md"]["text"] == "# notes"
    assert files[f"notes.txt -> {tmp_path / 'secret.env'}"]["inlined"] is False
    assert files[f"linked_dir -> {tmp_path / 'outside'}"]["skipped_reason"] == "symbolic link (not followed)"
    assert not any(p.startswith("linked_dir/") for p in files)


def test_rebuild_skips_unchanged_and_removes_stale(tmp_path, monkeypatch):
    runs, out = tmp_path / "runs", tmp_path / "data"
    finished_run(runs, "a")
    finished_run(runs, "b")
    cache = {}
    build.build(runs, out, cache, quiet=True)
    calls = []
    real = build.build_run
    monkeypatch.setattr(build, "build_run", lambda d, now=None: calls.append(d.name) or real(d, now))
    write(runs / "b" / "gpu_metrics.jsonl", "")  # b changed
    import shutil
    shutil.rmtree(runs / "a")
    index = build.build(runs, out, cache, quiet=True)
    assert calls == ["b"] and [r["run_id"] for r in index["runs"]] == ["b"]
    assert not (out / "a.json").exists() and (out / "b.json").exists()
    assert json.loads((out / "b.json").read_text())["gpu_metrics"] is None


def test_readers_tolerate_bad_input(tmp_path):
    p = tmp_path / "s.jsonl"
    write(p, 'WARNING: not json\n{"type": "a"}\n[2026-10-05T03:00:00+00:00] {"type": "b"}\n[bad] {"type": \n')
    assert build.read_stream(p) == [(None, {"type": "a"}), ("2026-10-05T03:00:00.000Z", {"type": "b"})]
    assert build.read_stream(tmp_path / "missing") == [] and build.read_jsonl(tmp_path / "missing") == []
    assert build.read_gpu_metrics(tmp_path) is None
    assert build.epoch("2026-10-05 03:00:00") == build.epoch("2026-10-05T03:00:00Z") == build.epoch(1791169200000)
    assert build.tidy_output("plain") == "plain" and build.tidy_output("[{'type': broken") == "[{'type': broken"


def test_jobs_from_events_deadline():
    jobs = build.jobs_from_events([
        {"t": 1, "kind": "admitted", "job_id": 1, "request": {"gpus": 1}},
        {"t": 2, "kind": "started", "job_id": 1},
        {"t": 3, "kind": "admitted", "job_id": 2, "request": {"gpus": 1}},
        {"t": 4, "kind": "create_failed", "job_id": 2, "error": "boom"},
        {"t": 9, "kind": "deadline"},
    ])
    assert jobs[1]["terminated_by"] == "deadline" and jobs[1]["status"] == "RUNNING"
    assert jobs[2]["status"] == "ERROR" and jobs[2]["error"] == "boom" and jobs[2]["terminated_by"] is None


def test_trace_from_live_capture(tmp_path):
    """The launcher's capture files: the harness command's stdout chunks, split mid-line."""
    run = tmp_path / "r1"
    (run / "capture").mkdir(parents=True)
    events = [{"type": "system", "subtype": "init", "session_id": "s", "model": "m", "tools": []},
              {"type": "assistant", "message": {"content": [{"type": "text", "text": "hi"}], "usage": {}}}]
    text = "".join(json.dumps(e) + "\n" for e in events)
    records = [{"kind": "exec", "t": 1, "command": "claude --print ... | tee /logs/agent/claude-code.txt"},
               {"t": 2, "stream": "stdout", "data": text[:30]},
               {"t": 3, "stream": "stdout", "data": text[30:]},
               {"kind": "exit", "t": 4, "returncode": 0}]
    (run / "capture" / "agent-x-00002.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (run / "capture" / "agent-x-00001.jsonl").write_text(json.dumps({"kind": "exec", "t": 0, "command": "mkdir -p /logs"}) + "\n")
    stream = build.read_capture_stream(run)
    assert [o["type"] for _, o in stream] == ["system", "assistant"]
    assert stream[0][0].startswith("1970-01-01T00:00:03")  # stamped when the line's last chunk arrived
    assert build.read_trace(run, [], "claude-code")["source"] == "capture"


def test_judge_trace_from_its_stream(tmp_path):
    trial = tmp_path / "harbor" / "j" / "task__x"
    (trial / "verifier").mkdir(parents=True)
    events = [{"type": "system", "subtype": "init", "session_id": "s", "model": "m", "tools": []},
              {"type": "assistant", "message": {"content": [{"type": "text", "text": "verdict"}], "usage": {}}}]
    (trial / "verifier" / "judge_stream.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    judge = build.read_judge_stdout([trial])
    assert judge["format"] == "claude_code" and judge["events"]


def test_kept_alive_claude_session_is_one_session_with_its_last_total_cost():
    """With the session kept open, every turn starts with an init of the same session and ends with a
    result carrying the running total cost; a second process starts its total again."""
    def init(sid):
        return {"type": "system", "subtype": "init", "session_id": sid, "model": "m"}

    def result(total):
        return {"type": "result", "subtype": "success", "total_cost_usd": total, "result": "same as the last message",
                "usage": {"input_tokens": 1, "output_tokens": 10}}
    stream = [init("a"), result(2.0), init("a"), result(3.5), init("a"), result(4.0),  # one process: 4.0
              init("b"), result(1.0)]                                                  # a second one: 1.0
    events, sessions, usage = build.from_claude_stream([(float(i), o) for i, o in enumerate(stream)])
    assert [s["session_id"] for s in sessions] == ["a", "b"]
    assert usage["cost_usd"] == 5.0 and usage["output_tokens"] == 40  # tokens are per turn: they add up
    assert [e["subtype"] for e in events if e["type"] == "system"] == ["init", "turn_start", "turn_start", "init"]
