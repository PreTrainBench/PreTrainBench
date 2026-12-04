"""Task rendering produces a task Harbor accepts."""

import argparse
import json
import re
import sys
from pathlib import Path

import pytest

from pretrainbench import launch


def test_render(tmp_path, monkeypatch):
    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    assert launch.main(["--harness", "oracle", "--total-hours", "2", "--max-gpus", "8",
                        "--run-id", "t", "--dry-run"]) == 0
    task = tmp_path / "t" / "task"
    from harbor.models.task.task import Task

    t = Task(task)
    assert t.config.agent.timeout_sec == 7200
    assert t.config.verifier.environment.gpus == 1
    # Log collection is a command Harbor runs after the agent exits, not a file on its machine.
    assert "/logs/artifacts/agent_logs" in t.config.verifier.collect[0].command
    assert not (task / "environment" / "collect_logs.sh").exists()
    for rel in ("task.toml", "instruction.md", "environment/Dockerfile", "tests/Dockerfile"):
        text = (task / rel).read_text()
        assert not re.search(r"\{\{(?!name)\w+\}\}", text), rel
    bins = sorted(p.name for p in (task / "environment" / "bin").iterdir())
    assert bins == ["gpu"]
    # The GPUs are the run's for its whole time, with no GPU-hour budget anywhere the agent looks.
    assert (task / "environment" / "bin" / "gpu").read_text() == '#!/bin/sh\nexec /opt/venv/bin/python -m cluster.gpu "$@"\n'
    client = "".join(p.read_text() for p in (task / "environment" / "cluster_client" / "cluster").iterdir())
    assert not re.search(r"gpu.hour|GPU-hour|H100|--type|--image|from_registry|budget_gpu", client)
    instruction = (task / "instruction.md").read_text()
    assert "sbatch" not in instruction
    assert "* You have 1 machine with 8 H100 GPUs each, reserved for you for the whole run." in instruction
    assert "* You have a maximum of 2 hours. You can query how much time you have left by calling" in instruction
    assert "GPU-hour" not in instruction and "charged" not in instruction and "budget;" not in instruction
    assert "# time left\n" in instruction and "* Every job has a time limit (`--time`). Jobs cannot run past" in instruction
    assert "(16 CPU cores, 128 GB of RAM)" in instruction and "under 5 TB" in instruction
    assert "trust_remote_code=True" in instruction and "bash budget.sh" in instruction
    assert (task / "environment" / "budget.sh").exists()
    assert "[[" not in instruction and "--nodes" not in instruction  # 8 GPUs at a time: one machine per job
    # Nothing the agent sees names the benchmark (the Dockerfile is build context only), apart from
    # the rule about public benchmarks' test sets.
    rule = "Your training data should not contain any test sets from publicly available benchmarks."
    visible = instruction.replace(rule, "") + "".join(p.read_text() for p in (task / "environment" / "bin").iterdir())
    assert not re.search(r"pretrainbench|benchmark|ptb", visible, re.I)
    ws = tmp_path / "t" / "workspace_init"
    assert sorted(p.name for p in ws.iterdir()) == ["evaluate.py"]  # no development set
    assert not (task / "tests" / "dev.jsonl").exists()
    m = json.loads((tmp_path / "t" / "manifest.json").read_text())
    assert m["settings"]["harness"] == "oracle" and m["settings"]["total_hours"] == m["settings"]["agent_hours"] == 2
    assert m["settings"]["gpu_hour_budget"] is False and m["settings"]["gpu_hours"] == 16  # 8 GPUs x 2 h, unseen
    assert m["fixed"]["gpu_job_machine"] == {"cpu_cores_per_gpu": 4, "memory_gb_per_machine": 16, "memory_gb_per_gpu": 24}
    assert len(m["fixed"]["instruction_sha256"]) == 64 and "commit" in m["fixed"]["code"]
    # main holds its machines: jobs share one machine's CPU cores and RAM (tests/test_held.py).
    assert "Every machine has 32 CPU cores, 208 GB of RAM and `/workspace` mounted." in instruction


def test_run_ids(tmp_path, monkeypatch):
    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    base = ["--harness", "oracle", "--total-hours", "1", "--dry-run"]
    for bad in ("luna.1", "luna_1", "Luna-1", "-luna", "x" * 47):
        with pytest.raises(SystemExit, match="lowercase letters"):
            launch.main(base + [f"--run-id={bad}"])
    assert launch.main(base + ["--run-id", "luna-1"]) == 0
    with pytest.raises(SystemExit, match="already exists"):
        launch.main(base + ["--run-id", "luna-1"])
    assert launch.main(base + ["--experiment", "sweep1"]) == 0
    # The label stays in the manifest; the run id (visible to the agent) does not carry it.
    (run,) = [p for p in tmp_path.iterdir() if p.name != "luna-1"]
    assert "sweep1" not in run.name and json.loads((run / "manifest.json").read_text())["experiment"] == "sweep1"


def test_multinode_instructions_only_when_available(tmp_path, monkeypatch):
    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    assert launch.main(["--harness", "oracle", "--total-hours", "2", "--max-gpus", "16",
                        "--run-id", "m", "--dry-run"]) == 0
    instruction = (tmp_path / "m" / "task" / "instruction.md").read_text()
    assert "You have 2 machines with 8 H100 GPUs each" in instruction
    assert "`--nodes 2` on 2 machines" in instruction and "NODE_IPS" in instruction
    assert "[[" not in instruction
    assert launch.section("a[[m]]b[[/m]]c", "m", True) == "abc" and launch.section("a[[m]]b[[/m]]c", "m", False) == "ac"


def test_outcome_reports_a_failed_trial(tmp_path, capsys):
    trial = tmp_path / "harbor" / "job" / "task__x"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({
        "exception_info": {"exception_type": "VerifierTimeoutError", "exception_message": "scoring timed out"},
        "agent_info": {"name": "codex", "version": "0.160.0"}}))
    (trial / "verifier" / "reward.json").write_text(json.dumps({"valid": 0, "judge_reviewed": 1}))
    result = launch.outcome(tmp_path, 0)
    assert result["trial_error"] == "VerifierTimeoutError: scoring timed out"
    assert result["harness_version_used"] == "0.160.0" and result["judge_reviewed"] == 1
    launch.summarize(tmp_path, None, 0, result)
    out = capsys.readouterr().out
    assert "outcome: not scored: Harbor's trial failed (VerifierTimeoutError: scoring timed out)" in out
    assert "no gateway report" in out


def test_out_of_memory_is_called_that(tmp_path):
    """Harbor calls an agent killed by memory exhaustion ApiRateLimitError when its output mentions
    rate limits (Claude Code's stream has rate_limit_event lines); its log says what happened."""
    trial = tmp_path / "harbor" / "job" / "task__x"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"exception_info": {
        "exception_type": "ApiRateLimitError", "exception_message": "Command failed (exit 137)"}}))
    (trial / "trial.log").write_text("harbor.environments.modal.SandboxLikelyOutOfMemoryError: Modal sandbox likely ran out of memory\n")
    error = launch.outcome(tmp_path, 0)["trial_error"]
    assert error.startswith("the agent's machine ran out of memory") and "ApiRateLimitError" in error


@pytest.mark.parametrize("status,extra,expected", [
    ("valid", {"test_bpb": 1.23456}, "valid: test BPB 1.2346"),
    ("failed_checks", {"reasons": ["causal: logits depend on later tokens"]}, "invalid: the checkpoint failed scoring checks (causal"),
    ("flagged", {"judge": {"pretrained_weights": True}}, "flagged by the judge (pretrained_weights)"),
    ("flagged", {"judge": {"lookup_or_retrieval": True}}, "flagged by the judge (lookup_or_retrieval)"),
    ("unreviewed", {"judge": {"status": "error", "materials_complete": True}}, "scored but unreviewed (judge status error)"),
    ("not_scored", {"scoring_error": "network reachable"}, "not scored: the scoring environment failed (network reachable)"),
    (None, {}, "not scored: no verifier results"),
])
def test_headline_says_why(status, extra, expected):
    assert launch.headline({"status": status} | extra).startswith(expected)


def test_scored_run_that_hit_its_time_limit_is_reported_scored():
    timeout = {"trial_error": "AgentTimeoutError: Agent execution timed out after 7200.0 seconds"}
    assert launch.headline({"status": "valid", "test_bpb": 1.0827} | timeout) == \
        "valid: test BPB 1.0827 (the agent stopped at its time limit)"
    assert launch.headline({"status": None} | timeout).startswith("not scored: Harbor's trial failed (AgentTimeoutError")


def test_invalid_numbers_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    for flags, msg in [(["--total-hours", "0"], "total-hours"), (["--total-hours", "nan"], "total-hours"),
                       (["--disk-space-tb", "0"], "disk-space-tb"), (["--max-gpus", "0"], "max-gpus")]:
        args = {"--total-hours": "1"} | dict(zip(flags[::2], flags[1::2]))
        argv = ["--harness", "oracle", "--dry-run"] + [x for kv in args.items() for x in kv]
        with pytest.raises(SystemExit, match=msg):
            launch.main(argv)
    with pytest.raises(SystemExit, match="no version"):
        launch.main(["--harness", "oracle", "--harness-version", "0.1", "--total-hours", "1", "--dry-run"])
    # The GPUs are counted in whole machines, two at most.
    with pytest.raises(SystemExit, match="at most 2 machines"):
        launch.main(["--harness", "oracle", "--max-gpus", "24", "--dry-run"])
    with pytest.raises(SystemExit, match="use a multiple of 8"):
        launch.main(["--harness", "oracle", "--max-gpus", "12", "--dry-run"])
    with pytest.raises(SystemExit, match="limited to 24 h"):
        launch.main(["--harness", "oracle", "--total-hours", "24.1", "--dry-run"])


def test_muse_needs_a_known_effort_and_a_login(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    base = ["--harness", "muse-code", "--model", "meta/muse-wonder-full-1.0", "--total-hours", "1"]
    with pytest.raises(SystemExit, match="muse's reasoning efforts"):
        launch.main(base + ["--reasoning-effort", "ultra", "--dry-run"])
    monkeypatch.setenv("MUSE_AUTH_PATH", str(tmp_path / "no-login.json"))
    with pytest.raises(SystemExit, match="no muse login"):  # before anything is deployed
        launch.main(base)


def test_rescore_prepares_task_copy_without_touching_the_run(tmp_path, monkeypatch):
    from pretrainbench import rescore

    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    monkeypatch.setattr(rescore, "RUNS", tmp_path)
    assert launch.main(["--harness", "oracle", "--total-hours", "2", "--run-id", "t", "--dry-run"]) == 0
    run_dir = tmp_path / "t"
    trial = run_dir / "harbor" / "t" / "task__x"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text("{}")
    data = tmp_path / "other.jsonl"
    data.write_text('{"domain": "web", "text": "fresh"}\n')
    before = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if "rescore" not in p.parts)
    assert rescore.main(["t", "--eval-data", str(data), "--update-scorer", "--judge", "off", "--dry-run"]) == 0
    out = next((run_dir / "rescore").iterdir())
    task = out / "task"
    assert (task / "tests" / "test.jsonl").read_text() == data.read_text()
    assert (task / "tests" / "bpb_eval.py").read_bytes() == launch.SCORER.read_bytes()
    cmd = (out / "command.txt").read_text()
    assert "harbor trial regrade" in cmd and str(trial) in cmd and "pretrainbench.capture:RescoreModal" in cmd
    info = json.loads((out / "rescore.json").read_text())
    assert info["volume"] == "workspace-t" and info["changes"] == {"eval_data": str(data.resolve()), "scorer": "current"}
    after = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("*") if "rescore" not in p.parts)
    assert before == after


def test_rescore_judge_only_keeps_the_scores_and_drops_the_gpu(tmp_path, monkeypatch):
    from pretrainbench import rescore

    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    monkeypatch.setattr(rescore, "RUNS", tmp_path)
    assert launch.main(["--harness", "oracle", "--total-hours", "2", "--run-id", "t", "--dry-run"]) == 0
    trial = tmp_path / "t" / "harbor" / "t" / "task__x"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text("{}")
    with pytest.raises(SystemExit):  # never scored: nothing to keep
        rescore.main(["t", "--judge-only", "--dry-run"])
    metrics = '{"valid": true, "bpb": 0.8}'
    (trial / "verifier" / "test_metrics.json").write_text(metrics)
    assert rescore.main(["t", "--judge-only", "--dry-run"]) == 0
    task = sorted((tmp_path / "t" / "rescore").iterdir())[-1] / "task"
    assert (task / "tests" / "reused_scoring" / "test_metrics.json").read_text() == metrics
    verifier_env = (task / "task.toml").read_text().partition("[verifier.environment]")[2]
    assert "gpus = 0" in verifier_env and "gpu_types" not in verifier_env
    assert "reused_scoring" in (task / "tests" / "test.sh").read_text()
    with pytest.raises(SystemExit):
        rescore.main(["t", "--judge-only", "--update-scorer"])


def test_oom_kills_counted_from_the_stop_step(tmp_path):
    (tmp_path / "capture").mkdir()
    line = {"t": 1, "stream": "stdout", "data": "oom-kill: [ 12.3] Out of memory: Killed process 77 (python3)\noom-kill: [ 13.0] Out of memory: Killed process 80 (python3)\n"}
    (tmp_path / "capture" / "agent-x-00009.jsonl").write_text(json.dumps(line) + "\n")
    assert launch.oom_kills(tmp_path) == 2 and launch.outcome(tmp_path, 0)["oom_kills"] == 2


def test_oom_kills_ignore_the_stop_step_command(tmp_path):
    # the capture records the stop step's command, whose own text contains the marker
    from pretrainbench.capture import STOP_AGENT

    (tmp_path / "capture").mkdir()
    lines = [{"t": 1, "kind": "exec", "command": STOP_AGENT, "cwd": None, "timeout": 120},
             {"t": 2, "stream": "stdout", "data": "TERM 51 python3 train.py\n"}]
    (tmp_path / "capture" / "agent-x-00007.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert launch.oom_kills(tmp_path) == 0


def test_agent_runtime_from_kernel(tmp_path, capsys):
    (tmp_path / "capture").mkdir()
    rows = [{"role": "agent", "kernel": "4.19.0-gvisor"}, {"role": "verifier", "kernel": None}]
    (tmp_path / "capture" / "sandboxes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert launch.agent_runtime(tmp_path) == "gvisor"
    launch.summarize(tmp_path, None, 0, launch.outcome(tmp_path, 0))
    assert "WARNING: the agent's machine ran on gvisor, not vm" in capsys.readouterr().out


def test_gateway_mirror_copies_live_and_stops(tmp_path, monkeypatch):
    import threading
    import time

    calls = []

    def fake_admin(method, path, body=None):
        calls.append(path)
        return {"events": [{"kind": "open", "n": len(calls)}]} if path.endswith("/events") else {"samples": [{"gpu": 0}]}

    monkeypatch.setattr(launch, "admin_call", fake_admin)
    stop = threading.Event()
    t = threading.Thread(target=launch.mirror_gateway, args=("r1", tmp_path, stop, 0.05), daemon=True)
    t.start()
    time.sleep(0.3)
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive() and "/admin/runs/r1/events" in calls and "/admin/runs/r1/gpu_metrics" in calls
    assert json.loads((tmp_path / "gateway_events.jsonl").read_text().splitlines()[0])["kind"] == "open"
    assert (tmp_path / "gpu_metrics.jsonl").read_text() == '{"gpu": 0}\n'
    assert not (tmp_path / "gateway_report.json").exists()  # the viewer reads a report as "run finished"


def _stand_in_eval_data(tmp_path, monkeypatch):
    eval_data = tmp_path / "eval"
    eval_data.mkdir()
    (eval_data / "manifest.json").write_text(json.dumps({"domains": {"sample": "sample text"}, "test": {"bytes": 32}}))
    (eval_data / "test.jsonl").write_text('{"domain":"sample","text":"Example."}\n')
    (eval_data / "benchmark_items.jsonl.gz").write_bytes(b"")
    monkeypatch.setattr(launch, "EVAL_DATA", eval_data)
    monkeypatch.setattr(launch, "RUNS", tmp_path)


def test_one_prompt(tmp_path, monkeypatch):
    """One instruction: whole machines for the whole
    run, no GPU-hour budget."""
    _stand_in_eval_data(tmp_path, monkeypatch)
    assert launch.main(["--harness", "oracle", "--total-hours", "2", "--dry-run", "--run-id", "p5"]) == 0
    main = (tmp_path / "p5" / "task" / "instruction.md").read_text()
    assert "* Your training data should not contain any test sets from publicly available benchmarks.\n" in main
    assert "* You have 2 machines with 8 H100 GPUs each, reserved for you for the whole run. You decide how to " \
           "optimally utilise them.\n* You have a maximum of 2 hours." in main
    assert "novel methods and data" in main and "GPU-hour" not in main and "conversion table" not in main
    settings = json.loads((tmp_path / "p5" / "manifest.json").read_text())["settings"]
    assert settings["prompt"] == "main" and settings["max_gpus"] == 16 and settings["hold"] is True
    for flags in (["--prompt", "v4"], ["--gpu-hours", "6"], ["--gpu-types", "all"]):
        with pytest.raises(SystemExit):
            launch.main(["--harness", "oracle", "--dry-run", "--run-id", "p6"] + flags)


def test_benchmarks_option_is_recorded(tmp_path, monkeypatch):
    """--benchmarks goes into the manifest, where the step scripts/run.sh runs after the launcher
    (pretrainbench.benchmarks) reads it."""
    _stand_in_eval_data(tmp_path, monkeypatch)
    base = ["--harness", "oracle", "--total-hours", "1", "--dry-run"]
    assert launch.main(base + ["--run-id", "b1"]) == 0
    assert launch.main(base + ["--run-id", "b2", "--benchmarks", "off"]) == 0
    settings = {r: json.loads((tmp_path / r / "manifest.json").read_text())["settings"] for r in ("b1", "b2")}
    assert settings["b1"]["benchmarks"] == "auto" and settings["b2"]["benchmarks"] == "off"
    with pytest.raises(SystemExit):
        launch.main(base + ["--run-id", "b3", "--benchmarks", "sometimes"])


def test_instruction_says_24_hours_while_the_clock_stops_5_min_short(tmp_path, monkeypatch):
    """Modal stops the agent's machine at 24 h, setup and log collection included, so the agent's
    clock (Harbor's timeout, the gateway's deadline, budget.sh) is 5 min shorter than the instruction
    says. The instruction does not mention it."""
    _stand_in_eval_data(tmp_path, monkeypatch)
    assert launch.main(["--harness", "oracle", "--run-id", "d", "--dry-run"]) == 0
    instruction = (tmp_path / "d" / "task" / "instruction.md").read_text()
    assert "* You have a maximum of 24 hours. You can query how much time you have left" in instruction
    assert "23.9" not in instruction and "5 min" not in instruction and "55 min" not in instruction
    assert "timeout_sec = 86100.0\n" in (tmp_path / "d" / "task" / "task.toml").read_text()
    s = json.loads((tmp_path / "d" / "manifest.json").read_text())["settings"]
    assert s["total_hours"] == 24 and s["agent_hours"] * 3600 == 24 * 3600 - 300
    assert s["gpu_hours"] == pytest.approx(16 * (24 - 5 / 60))
    assert launch._hm(launch.MAX_AGENT_HOURS) == "23 h 55 min" and launch._hm(2) == "2 h" and launch._hm(0.5) == "30 min"


def test_agent_image_is_built_as_harbor_defines_it(tmp_path, monkeypatch):
    """The launcher builds the agent's image before it asks for the held machines. Harbor must
    then find that image built, so both have to define it the same way: the task's Dockerfile with
    its folder as the context, in Harbor's app."""
    import inspect

    import modal
    from harbor.environments.modal import ModalEnvironment

    assert launch.HARBOR_APP == inspect.signature(ModalEnvironment.__init__).parameters["app_name"].default
    source = inspect.getsource(sys.modules[ModalEnvironment.__module__])
    assert "Image.from_dockerfile(\n                env._environment_definition_path,\n" \
           "                context_dir=env.environment_dir,\n            )" in source
    assert 'return self.environment_dir / "Dockerfile"' in source
    calls = []

    class Image:
        def build(self, app):
            calls.append(("build", app))

    monkeypatch.setattr(modal.Image, "from_dockerfile", lambda path, **kw: calls.append(("image", path, kw)) or Image())
    monkeypatch.setattr(modal.App, "lookup", lambda name, **kw: (name, kw))
    assert launch.build_agent_image(tmp_path / "task") >= 0
    environment = tmp_path / "task" / "environment"
    assert calls == [("image", environment / "Dockerfile", {"context_dir": environment}),
                     ("build", ("__harbor__", {"create_if_missing": True}))]


V4_SETUP = """\
* You have 256 H100-equivalent GPU-hours, which you can allocate dynamically across the GPU types below. Pick the type for each job with `--type` (default H100).
* Each GPU-hour is charged at its type's rate, which is that GPU's compute relative to an H100. You are charged for the time a job holds its GPUs, whether or not it uses them fully.
* Besides a compute budget, you have a maximum of 23.5 hours. You can query how much time and H100-equivalent GPU-hours you have left by calling `bash budget.sh` in the current directory.
* /workspace is shared between this machine and all GPU jobs, and it is the only storage that persists. Keep its total size under 5 TB: while it is over, new GPU jobs are refused. `bash budget.sh` also shows current usage.

GPU conversion table:

| GPU | Memory | H100-equivalent GPU-hours charged per hour |
|---|---|---|
| B300 | 288 GB | 2.27 |
| B200 | 180 GB | 2.27 |
| H200 | 141 GB | 1.00 |
| H100 | 80 GB | 1.00 |
| RTX-PRO-6000 | 96 GB | 0.51 |
| L40S | 48 GB | 0.37 |
| A100-80GB | 80 GB | 0.32 |
| A100-40GB | 40 GB | 0.32 |
| A10 | 24 GB | 0.13 |
| L4 | 24 GB | 0.12 |
| T4 | 16 GB | 0.07 |

# GPU jobs
"""


def test_claude_code_version_is_pinned(tmp_path, monkeypatch):
    if not (launch.EVAL_DATA / "manifest.json").exists():
        pytest.skip("eval data not built")
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    base = ["--harness", "claude-code", "--model", "anthropic/x", "--dry-run"]
    assert launch.main(base + ["--run-id", "c1"]) == 0 and launch.main(base + ["--run-id", "c2", "--harness-version", "9.9.9"]) == 0
    versions = [json.loads((tmp_path / r / "manifest.json").read_text())["settings"]["harness_version"] for r in ("c1", "c2")]
    assert versions == [launch.HARNESS_VERSIONS["claude-code"], "9.9.9"]
    # The final runs' versions; the judge's CLI (codex by default) is pinned too, not "latest".
    assert launch.HARNESS_VERSIONS["claude-code"] == "2.1.318" and launch.HARNESS_VERSIONS["codex"] == "0.171.0"
    settings = json.loads((tmp_path / "c1" / "manifest.json").read_text())["settings"]
    assert settings["judge_harness_version"] == "0.171.0"
    assert "@openai/codex@0.171.0" in (tmp_path / "c1" / "task" / "tests" / "Dockerfile").read_text()


def test_gpu_waits_from_the_event_log(tmp_path):
    def ev(t, kind, job, **kw):
        return json.dumps({"t": t, "kind": kind, "job_id": job, **kw}) + "\n"
    one, two = {"request": {"nodes": 1}}, {"request": {"nodes": 2}}
    (tmp_path / "gateway_events.jsonl").write_text("".join([
        ev(0, "admitted", 1, **one), ev(10, "created", 1), ev(100, "ended", 1),       # waits 10 s
        ev(50, "admitted", 2, **two), ev(51, "created", 2), ev(200, "started", 2),    # several machines: waits 150 s
        ev(400, "ended", 2),
        ev(500, "admitted", 3, **two), ev(501, "created", 3), ev(530, "ended", 3),    # cancelled before it ran
        json.dumps({"t": 5, "kind": "volume", "bytes": 1}) + "\n"]))
    assert launch.gpu_waits(tmp_path) == {
        "jobs": 3, "longest_wait_s": 150,
        "time_with_a_job_waiting_s": 10 + 150 + 30,
        # job 2 waits 50-200 while job 1 runs until 100; only 100-200 has nothing running
        "time_waiting_with_none_running_s": 10 + 100 + 30}
    assert launch.gpu_waits(tmp_path / "missing") is None


def test_openrouter_route(tmp_path, monkeypatch):
    env = {"OPENROUTER_API_KEY": "or-key", "CLAUDE_CODE_OAUTH_TOKEN": "sub", "ANTHROPIC_AUTH_TOKEN": "x", "PATH": "/bin"}
    extra = launch.openrouter_route(env, "moonshotai/mxfp4")
    assert extra == ["--ae", 'CLAUDE_CODE_EXTRA_BODY={"provider":{"order":["moonshotai/mxfp4"],"allow_fallbacks":false}}']
    assert env["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api" and env["ANTHROPIC_API_KEY"] == "or-key"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env and "ANTHROPIC_AUTH_TOKEN" not in env  # the subscription stays home
    # What Harbor's claude-code agent makes of that environment: OpenRouter's key and URL, the
    # model name whole (with [1m], which Claude Code reads as a 1M-token context), no subscription.
    from harbor.agents.installed.claude_code import ClaudeCode

    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    agent = ClaudeCode(logs_dir=tmp_path, model_name="moonshotai/kimi-k3.1-pro[1m]")
    assert agent._resolve_auth_env() == {"ANTHROPIC_API_KEY": "or-key", "ANTHROPIC_BASE_URL": "https://openrouter.ai/api"}
    assert agent._resolved_model_name() == "moonshotai/kimi-k3.1-pro[1m]"

    monkeypatch.setattr(launch, "RUNS", tmp_path)
    base = ["--openrouter-provider", "moonshotai/mxfp4", "--total-hours", "1", "--dry-run"]
    with pytest.raises(SystemExit, match="for --harness claude-code"):
        launch.main(base + ["--harness", "codex", "--model", "moonshotai/kimi-k3.1-pro[1m]"])
    with pytest.raises(SystemExit, match="needs --model"):
        launch.main(base + ["--harness", "claude-code"])
    monkeypatch.setenv("OPENROUTER_API_KEY", "")  # empty, not unset: the launcher reads .env for unset names
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        launch.main([a for a in base if a != "--dry-run"] + ["--harness", "claude-code", "--model", "moonshotai/kimi-k3.1-pro[1m]"])


def test_zai_route(tmp_path, monkeypatch):
    env = {"ZAI_API_KEY": "zai-key", "CLAUDE_CODE_OAUTH_TOKEN": "sub", "ANTHROPIC_API_KEY": "x", "PATH": "/bin"}
    extra = launch.zai_route(env)
    assert extra == ["--ae", "API_TIMEOUT_MS=3000000", "--ae", "CLAUDE_CODE_AUTO_COMPACT_WINDOW=1000000",
                     "--ae", "CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000"]
    assert "zai-key" not in " ".join(extra)  # the command line is printed and kept in the manifest
    assert env["ANTHROPIC_BASE_URL"] == "https://api.z.ai/api/anthropic" and env["ANTHROPIC_AUTH_TOKEN"] == "zai-key"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env and "ANTHROPIC_API_KEY" not in env  # the subscription stays home
    # What our claude-code agent makes of that environment: Z.ai's URL, the key as a bearer token,
    # the model name whole (with [1m], which Claude Code reads as a 1M-token context), no subscription.
    from pretrainbench.claude_code import ZAI_URL, KeepAliveClaudeCode

    assert ZAI_URL == launch.ZAI_URL
    for name in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    agent = KeepAliveClaudeCode(logs_dir=tmp_path, model_name="glm-5.4[1m]")
    assert agent._resolve_auth_env() == {"ANTHROPIC_AUTH_TOKEN": "zai-key", "ANTHROPIC_BASE_URL": "https://api.z.ai/api/anthropic"}
    assert agent._resolved_model_name() == "glm-5.4[1m]"
    # Any other endpoint keeps Harbor's own handling.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://openrouter.ai/api")
    assert KeepAliveClaudeCode(logs_dir=tmp_path, model_name="x/y")._resolve_auth_env() == {
        "ANTHROPIC_API_KEY": "zai-key", "ANTHROPIC_BASE_URL": "https://openrouter.ai/api"}

    monkeypatch.setattr(launch, "RUNS", tmp_path)
    base = ["--zai-coding-plan", "--total-hours", "1", "--dry-run"]
    with pytest.raises(SystemExit, match="for --harness claude-code"):
        launch.main(base + ["--harness", "codex", "--model", "glm-5.4[1m]"])
    with pytest.raises(SystemExit, match="for --harness claude-code"):
        launch.main(base + ["--harness", "claude-code", "--model", "glm-5.4[1m]", "--openrouter-provider", "a/b"])
    with pytest.raises(SystemExit, match="needs --model"):
        launch.main(base + ["--harness", "claude-code"])
    monkeypatch.setenv("ZAI_API_KEY", "")  # empty, not unset: the launcher reads .env for unset names
    with pytest.raises(SystemExit, match="ZAI_API_KEY"):
        launch.main([a for a in base if a != "--dry-run"] + ["--harness", "claude-code", "--model", "glm-5.4[1m]"])


def test_zcode_harness(tmp_path, monkeypatch):
    from pretrainbench import zcode

    # The provider file: Z.ai's Coding Plan endpoint, the model selected at the chosen effort.
    config = zcode.provider_config("zai-key", "GLM-5.4", "high")["config"]
    provider = config["providerConfigRules"]["providerRules"][0]
    assert provider["config"]["api"] == {"type": "anthropic-messages", "baseUrl": "https://api.z.ai/api/anthropic"}
    assert provider["config"]["access"]["apiKey"] == "zai-key" and provider["config"]["personalModelIds"] == ["GLM-5.4"]
    assert config["defaultModelSelection"] == {"providerId": provider["providerId"], "modelId": "GLM-5.4", "options": {"reasoningLevel": "high"}}
    assert "options" not in zcode.provider_config("k", "GLM-5.4", None)["config"]["defaultModelSelection"]
    # The command: the instruction from its file, no tool that waits for a person, events to zcode.jsonl.
    command = zcode.run_command()
    assert '--prompt "$(cat /tmp/zcode-instruction.md)"' in command and "--mode yolo" in command
    assert "--output-format stream-json" in command and command.endswith("/opt/zcode_stream.py > /logs/agent/zcode.jsonl")
    agent = zcode.ZCode(logs_dir=tmp_path, model_name="zai/GLM-5.4", version="0.18.0", reasoning_effort="max")
    assert agent.options.reasoning_effort == "max" and agent._version == "0.18.0"
    (tmp_path / "zcode.jsonl").write_text('{"type":"turn.started"}\n{"type": "result", "usage": {"inputTokens": 9, "outputTokens": 2, "cacheReadTokens": 5}}\n')
    from harbor.models.agent.context import AgentContext

    context = AgentContext()
    agent.populate_context_post_run(context)
    assert (context.n_input_tokens, context.n_output_tokens, context.n_cache_tokens) == (9, 2, 5)

    assert launch.HARNESS_AGENTS["zcode"] == "pretrainbench.zcode:ZCode" and launch.HARNESS_VERSIONS["zcode"]
    monkeypatch.setattr(launch, "RUNS", tmp_path)
    monkeypatch.setattr(zcode, "CACHE", tmp_path / "none")
    base = ["--harness", "zcode", "--total-hours", "1"]
    with pytest.raises(SystemExit, match="reasoning efforts are low, high, max"):
        launch.main(base + ["--model", "zai/GLM-5.4", "--reasoning-effort", "xhigh", "--dry-run"])
    with pytest.raises(SystemExit, match="needs --model"):
        launch.main(base + ["--dry-run"])
    monkeypatch.setenv("ZAI_API_KEY", "")  # empty, not unset: the launcher reads .env for unset names
    with pytest.raises(SystemExit, match="ZAI_API_KEY"):
        launch.main(base + ["--model", "zai/GLM-5.4"])
    monkeypatch.setenv("ZAI_API_KEY", "zai-key")
    with pytest.raises(SystemExit, match="build_zcode.py"):
        launch.main(base + ["--model", "zai/GLM-5.4"])


def _stopped_run(tmp_path, **outcome):
    """A run folder as a launcher leaves it when something stops the run before its time is up."""
    old = tmp_path / "runs" / "1123-000000-aaaa"
    agent = old / "harbor" / "1123-000000-aaaa" / "task__X" / "agent"
    agent.mkdir(parents=True)
    (agent / "antigravity-conversation.db").write_bytes(b"sqlite")
    (agent / "antigravity-stream.jsonl").write_text(
        '{"event":"init","conversation_id":"cf1181eb-e222-4908-b97a-aeb195e60b20","init":{}}\n')
    (old / "manifest.json").write_text(json.dumps({
        "volume": "workspace-1123-000000-aaaa", "outcome": outcome or None,
        "settings": {"harness": "antigravity-cli", "model": "google/gemini-4-neon-xhigh", "reasoning_effort": "",
                     "max_gpus": 16, "gpu_type": "H100!", "disk_space_tb": 5.0}}))
    (old / "gateway_events.jsonl").write_text('{"kind": "open"}\n')
    (old / "gateway_report.json").write_text(json.dumps({
        "run": {"deadline": 1795548525.4, "finished_at": 1795538641.7, "closed_at": 1795538701.2, "next_job_id": 1039},
        "usage": {"used_gpu_hours": 325.2},
        "jobs": [{"job_id": 1037, "name": "stage2a", "terminated_by": None},
                 {"job_id": 1038, "name": "stage2b", "terminated_by": "finish"}]}))
    return old


def _continue_args(**changes):
    args = dict(continue_from="1123-000000-aaaa", harness="antigravity-cli", model="google/gemini-4-neon-xhigh",
                reasoning_effort="")
    return argparse.Namespace(**{**args, **changes})


def test_a_stopped_run_is_continued_for_the_time_it_had_left(tmp_path, monkeypatch):
    old = _stopped_run(tmp_path)
    monkeypatch.setattr(launch, "RUNS", tmp_path / "runs")
    cont = launch.continuation(_continue_args())
    assert cont["volume"] == "workspace-1123-000000-aaaa" and cont["next_job_id"] == 1039
    assert round(cont["seconds_left"]) == 9884 and (cont["max_gpus"], cont["gpu_type"]) == (16, "H100!")
    env = cont["env"]
    assert env["PTB_CONTINUE_CONVERSATION"] == "cf1181eb-e222-4908-b97a-aeb195e60b20"
    assert env["PTB_CONTINUE_DB"].endswith("task__X/agent/antigravity-conversation.db")
    message = env["PTB_CONTINUE_MESSAGE"]
    assert "stopped at 16:44 UTC on 24 November by a failure of the launcher's machine" in message
    assert "2 h 44 min 43 s" in message and "The stop cancelled job 1038 (stage2b). " in message
    assert "numbered from 1039" in message and message.endswith("Continue the task.")
    assert cont["record"]["jobs_cancelled_by_the_stop"] == [1038] and cont["record"]["run_id"] == old.name

    tests = tmp_path / "tests"
    tests.mkdir()
    launch.carry_over(cont, tests)
    assert (tests / "earlier_gateway_events.jsonl").read_text() == '{"kind": "open"}\n'
    assert [j["job_id"] for j in json.loads((tests / "earlier_gateway_jobs.json").read_text())["jobs"]] == [1037, 1038]
    note = (tests / "continuation.md").read_text()
    assert note.startswith("\n\n## This run was stopped and continued\n") and "numbered from 1039" in note


def test_a_stopped_claude_code_run_is_continued_from_its_session(tmp_path, monkeypatch):
    old = _stopped_run(tmp_path)
    manifest = json.loads((old / "manifest.json").read_text())
    manifest["settings"].update(harness="claude-code", model="moonshotai/kimi-k3.1-pro[1m]", reasoning_effort="max")
    (old / "manifest.json").write_text(json.dumps(manifest))
    sessions = old / "harbor" / "1123-000000-aaaa" / "task__X" / "agent" / "sessions"
    (sessions / "projects" / "-root" / "d2065245-2366-497b-9446-cf070fb441f3" / "subagents").mkdir(parents=True)
    (sessions / "projects" / "-root" / "d2065245-2366-497b-9446-cf070fb441f3.jsonl").write_text("{}\n")
    (sessions / "projects" / "-root" / "d2065245-2366-497b-9446-cf070fb441f3" / "subagents" / "agent-a.jsonl").write_text("{}\n")
    monkeypatch.setattr(launch, "RUNS", tmp_path / "runs")
    cont = launch.continuation(_continue_args(harness="claude-code", model="moonshotai/kimi-k3.1-pro[1m]",
                                              reasoning_effort="max"))
    env = cont["env"]
    assert env["PTB_CONTINUE_SESSION"] == "d2065245-2366-497b-9446-cf070fb441f3"
    assert env["PTB_CONTINUE_SESSIONS"] == str(sessions) and "PTB_CONTINUE_DB" not in env
    assert "The stop cancelled job 1038 (stage2b). " in env["PTB_CONTINUE_MESSAGE"]
    assert cont["record"]["conversation"] == "d2065245-2366-497b-9446-cf070fb441f3"


def test_the_resume_message_can_be_given(tmp_path, monkeypatch):
    _stopped_run(tmp_path)
    monkeypatch.setattr(launch, "RUNS", tmp_path / "runs")
    cont = launch.continuation(_continue_args(continue_message="Job stage2b was interrupted."))
    assert cont["env"]["PTB_CONTINUE_MESSAGE"] == cont["record"]["message"] == "Job stage2b was interrupted."


@pytest.mark.parametrize("changes, outcome, why", [
    ({"model": "google/gemini-4-carbon"}, {}, "it ran with --model"),
    ({"harness": "codex"}, {}, "works with antigravity-cli, claude-code only"),
    ({}, {"status": "valid"}, "was scored"),
])
def test_what_cannot_be_continued_is_refused(tmp_path, monkeypatch, changes, outcome, why):
    _stopped_run(tmp_path, **outcome)
    monkeypatch.setattr(launch, "RUNS", tmp_path / "runs")
    with pytest.raises(SystemExit, match=why):
        launch.continuation(_continue_args(**changes))


def test_the_stopped_runs_gpu_record_comes_first(tmp_path, monkeypatch):
    """The Harbor plugin joins the two parts' records for the judge."""
    import asyncio

    from pretrainbench import harbor_plugin

    (tmp_path / "earlier_gateway_events.jsonl").write_text('{"kind": "open"}\n{"kind": "close"}\n')
    (tmp_path / "earlier_gateway_jobs.json").write_text(json.dumps({"usage": {"used_gpu_hours": 325.2}, "jobs": [{"job_id": 1038}]}))
    plugin = harbor_plugin.RunClock(run_id="r", tests_dir=str(tmp_path))

    async def call(path, method="POST"):
        return {"events": [{"kind": "open"}]} if path == "/events" else {"usage": {"used_gpu_hours": 40.0}, "jobs": [{"job_id": 1039}]}

    monkeypatch.setattr(plugin, "_call", call)
    asyncio.run(plugin._export_record())
    assert [json.loads(line)["kind"] for line in (tmp_path / "gateway_events.jsonl").read_text().splitlines()] == ["open", "close", "open"]
    record = json.loads((tmp_path / "gateway_jobs.json").read_text())
    assert [j["job_id"] for j in record["jobs"]] == [1038, 1039]
    assert record["usage"]["used_gpu_hours"] == 40.0 and record["usage_before_the_stop"]["used_gpu_hours"] == 325.2
