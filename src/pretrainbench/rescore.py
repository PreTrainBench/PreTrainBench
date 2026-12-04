"""Score a finished run again without re-running the agent: same checkpoint, a new verifier.

    uv run python -m pretrainbench.rescore <run-id>                                # judge and score again
    uv run python -m pretrainbench.rescore <run-id> --eval-data data/fresh/2026-11/test.jsonl
    uv run python -m pretrainbench.rescore <run-id> --update-scorer --judge off
    uv run python -m pretrainbench.rescore <run-id> --update-judge-prompt          # judge with today's prompt
    uv run python -m pretrainbench.rescore <run-id> --judge-only                   # judge again, keep the scores
    uv run python -m pretrainbench.rescore <run-id> --model-dir results/main/checkpoints/step_0024000
                                                    # a run that ended before writing final_model

This wraps `harbor trial regrade`, which on its own cannot score a run: it builds the verifier
in a fresh environment without the run's volume, and the checkpoint lives only there
(/workspace/final_model is never among Harbor's artifacts). Here the verifier gets the run's
volume, the judge's login, and optionally another held-out set (--eval-data) or the current
scorer (--update-scorer). With --judge-only the verifier keeps the run's own test scores (copied
from its first verifier's output, which the agent never had access to) and needs no GPU, for
a run whose judge failed. The original results are not touched: everything goes to
runs/<run-id>/rescore/<timestamp>/ (its own task copy, Harbor output, capture and outcome).
The run's volume must still exist; no gateway is needed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from pretrainbench.config import MAX_SANDBOX_TIMEOUT_S
from pretrainbench.launch import (EVAL_DATA, ROOT, RUNS, SCORER, TASK_TEMPLATE, headline, judge_login, load_dotenv,
                                  outcome)

ENV_KWARGS = "PRETRAINBENCH_ENV_KWARGS"  # read by capture.RescoreModal


def latest_trial(run_dir: Path) -> Path:
    """The run's Harbor trial directory (the one with a result.json; regrade needs it)."""
    results = sorted((run_dir / "harbor").glob("*/*/result.json"))
    if not results:
        raise SystemExit(f"{run_dir}: no Harbor trial with a result.json; nothing to rescore")
    return results[-1].parent


def kept_scores(run_dir: Path) -> Path:
    """The run's first verifier output, for --judge-only: it must hold real test scores."""
    src = latest_trial(run_dir) / "verifier"
    try:
        metrics = json.loads((src / "test_metrics.json").read_text())
    except (OSError, ValueError):
        raise SystemExit(f"{src}: no test_metrics.json to keep; rescore without --judge-only") from None
    if metrics.get("scoring_error") or "bpb" not in metrics:
        raise SystemExit(f"{src}: the run was never scored; rescore without --judge-only")
    return src


def prepare(run_dir: Path, out: Path, args: argparse.Namespace) -> tuple[Path, dict]:
    """The task copy the new verifier is built from, and the environment kwargs it needs."""
    manifest = json.loads((run_dir / "manifest.json").read_text())
    task = out / "task"
    shutil.copytree(run_dir / "task", task, ignore=shutil.ignore_patterns("__pycache__"))
    changes = {}
    if args.eval_data:
        shutil.copy(args.eval_data, task / "tests" / "test.jsonl")
        changes["eval_data"] = str(Path(args.eval_data).resolve())
    if args.update_scorer:
        shutil.copy(SCORER, task / "tests" / "bpb_eval.py")
        changes["scorer"] = "current"
    if args.update_judge_prompt:
        shutil.copy(TASK_TEMPLATE / "tests" / "judge_prompt.md", task / "tests" / "judge_prompt.md")
        changes["judge_prompt"] = "current"
    if args.judge_only:
        src = kept_scores(run_dir)
        keep = task / "tests" / "reused_scoring"  # test.sh copies these instead of scoring
        keep.mkdir()
        for name in ("test_metrics.json", "test_scoring.txt"):
            if (src / name).exists():
                shutil.copy(src / name, keep / name)
        toml = task / "task.toml"  # no scoring, so the verifier needs no GPU
        head, sep, rest = toml.read_text().partition("[verifier.environment]")
        rest = re.sub(r"(?m)^gpus = \d+$", "gpus = 0", rest, count=1)
        rest = re.sub(r"(?m)^gpu_types = .*\n", "", rest, count=1)
        toml.write_text(head + sep + rest)
        changes["scoring"] = f"kept from {src}"
    # The current judge code and verifier script (how the review runs: retries, timeouts); the
    # run's judge prompt and scorer stay, as they define what is checked and how it is scored.
    for name in ("judge.py", "contamination_check.py", "reward.py", "test.sh"):
        shutil.copy(TASK_TEMPLATE / "tests" / name, task / "tests" / name)
    if args.model_dir:  # the judge still reviews the run as it was: final_model missing, the run cut short
        test_sh = task / "tests" / "test.sh"
        text, n = re.subn(r"(?m)^MODEL=/workspace/final_model$", f"MODEL=/workspace/{args.model_dir}", test_sh.read_text())
        if n != 1:
            raise SystemExit(f"{test_sh}: no MODEL=/workspace/final_model line to replace")
        test_sh.write_text(text)
        changes["model_dir"] = f"/workspace/{args.model_dir}"
    shutil.copy(EVAL_DATA / "benchmark_items.jsonl.gz", task / "tests" / "benchmark_items.jsonl.gz")
    kwargs = {
        "capture_dir": str(out / "capture"),
        "volumes": {"/workspace": manifest["volume"]},
        "labels": {"alloc": manifest["run_id"]},
        "sandbox_timeout_secs": MAX_SANDBOX_TIMEOUT_S,
    }
    (out / "rescore.json").write_text(json.dumps({
        "run_id": manifest["run_id"], "volume": manifest["volume"], "source_trial": str(latest_trial(run_dir)),
        "changes": changes, "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, indent=2))
    return task, kwargs


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_id")
    p.add_argument("--eval-data", help="another held-out set (test.jsonl) to score on")
    p.add_argument("--update-scorer", action="store_true", help="score with the current bpb_eval.py, not the run's")
    p.add_argument("--update-judge-prompt", action="store_true", help="judge with the current judge_prompt.md, not the run's")
    p.add_argument("--judge", choices=["auto", "off"], default="auto", help="auto: judge again if a login is available")
    p.add_argument("--judge-only", action="store_true", help="judge again and keep the run's test scores (no GPU)")
    p.add_argument("--model-dir", metavar="PATH", help="score this folder on the run's volume (relative to /workspace) "
                   "instead of final_model, for a run that ended before writing one")
    p.add_argument("--dry-run", action="store_true", help="prepare the task copy and print the command only")
    args = p.parse_args(argv)
    if args.judge_only and (args.eval_data or args.update_scorer or args.model_dir or args.judge == "off"):
        p.error("--judge-only keeps the scores and judges: not with --eval-data, --update-scorer, --model-dir or --judge off")
    if args.model_dir:
        args.model_dir = args.model_dir.strip("/")
        if not args.model_dir or ".." in Path(args.model_dir).parts:
            p.error("--model-dir: a folder under /workspace, such as results/main/checkpoints/step_0024000")
    run_dir = RUNS / args.run_id
    if not (run_dir / "manifest.json").exists():
        raise SystemExit(f"no run {args.run_id} under {RUNS}")
    if args.judge_only:
        kept_scores(run_dir)  # refuse before making the rescore folder
    out = run_dir / "rescore" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    task, kwargs = prepare(run_dir, out, args)
    trial = latest_trial(run_dir)
    judge_harness = json.loads((run_dir / "manifest.json").read_text())["settings"].get("judge_harness", "codex")
    env = dict(os.environ, **{ENV_KWARGS: json.dumps(kwargs)})
    # The task's [environment.env] names the agent machine's gateway settings, which Harbor
    # requires to exist even though a regrade starts no agent machine (and no gateway runs now).
    env.setdefault("CLUSTER_API_URL", "unused-in-rescore")
    env.setdefault("CLUSTER_TOKEN", "unused-in-rescore")
    login = judge_login(judge_harness) if args.judge == "auto" else None
    if login:
        env["JUDGE_AUTH_B64"] = login
    else:
        env.pop("JUDGE_AUTH_B64", None)
        print(f"judge {'off' if args.judge == 'off' else 'skipped (no login)'}: the result will be unreviewed")
    cmd = ["harbor", "trial", "regrade", str(trial), "-p", str(task), "-e", "pretrainbench.capture:RescoreModal",
           "-o", str(out / "harbor" / args.run_id), "--trial-name", args.run_id]
    (out / "command.txt").write_text(" ".join(cmd) + "\n")
    print(f"rescoring {args.run_id} from {trial}\n  task copy: {task}\n  output: {out}")
    if args.dry_run:
        print("  " + " ".join(cmd))
        return 0
    rc = subprocess.call(cmd, env=env)
    try:  # the verifier ends itself 10 minutes after scoring; do not leave it around if Harbor did
        from pretrainbench.gateway import agent_machine

        agent_machine.retire(args.run_id, verifier=True)
    except Exception as exc:  # noqa: BLE001
        print(f"could not check for a leftover verifier: {exc}")
    result = outcome(out, rc)
    (out / "outcome.json").write_text(json.dumps(result, indent=2))
    if rc != 0:
        print(f"harbor trial regrade failed (exit {rc}); its error is above")
    print(f"outcome: {headline(result)}\n(the run's own manifest.json and results are unchanged; see {out})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
