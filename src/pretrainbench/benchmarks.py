"""Few-shot benchmarks for a finished run's final model, with no one having to start them.

    uv run python -m pretrainbench.benchmarks <run-id>              # scripts/run.sh runs this after every run
    uv run python -m pretrainbench.benchmarks <run-id> --dry-run    # the plan only, nothing on Modal
    uv run python -m pretrainbench.benchmarks <run-id> --force      # a run the manifest says to skip

scripts/run.sh runs it once the launcher has exited: the run's held GPUs are released by then, and
nothing here can change the run's outcome or the launcher's exit code. The model is the run's
/workspace/final_model, read from the volume its manifest names (a continued run uses an earlier
run's volume). It goes through all 47 tasks of the suite (evals/sandbox/tasks.py), split over four
H100 sandboxes (evals/run.py), then executes the MultiPL-E programs in CPU sandboxes
(evals/multipl_e.py), scores GSM8K-Platinum if its lookup map is present (evals/gsm8k_platinum.py),
and merges the files into runs/<run-id>/benchmarks/:

  <name>.json                 the merged results, as in evals/results/ (only when every task has a result)
  <name>.multipl_e.json       the MultiPL-E execution outcomes (when MultiPL-E ran)
  <name>.gsm8k_platinum.json  the GSM8K-Platinum per-question scores (when the map is present)
  summary.json                the combined score, group scores, each task's score, H100-hours and failures

<name> is the run's experiment (scripts/run.sh's first argument), or its run id if it has none. The
manifest's "benchmarks" entry says whether they ran and where the results are, or why they were
skipped or failed. They are skipped for a run launched with --benchmarks off, a test run
(--gpu-type cpu or --verifier-gpu none), a run that was not scored (--force runs them anyway) and
a run with no final model. On an error or an interrupt, the sandboxes it started are terminated.
Running it again finishes what is missing: the sandboxes' tags are the run id plus -a to -d, and a
sandbox skips the tasks its tag already has in the evals volume.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import signal
import sys
from pathlib import Path

import modal

from pretrainbench.launch import ROOT, RUNS, _ignore_signals, _interrupt, load_dotenv

sys.path.insert(0, str(ROOT))  # evals/ is a folder of scripts, not an installed package
from evals import gsm8k_platinum, merge, multipl_e, prepare, score, table  # noqa: E402
from evals import run as evals_run  # noqa: E402
from tasks import LIKELIHOOD, MULTIPL_E, SUITES  # noqa: E402  (evals/sandbox/tasks.py, put on path by evals/run.py)

ORDER = list(SUITES["default"])
# Balanced across four H100 sandboxes: likelihood tasks; math + TriviaQA; as-is code; tight code.
SPLITS = [
    list(LIKELIHOOD),
    ["gsm8k_cot_number", "gsm_symbolic_cot_number", "triviaqa_f1"],
    ["mbpp_plus_tests", "humaneval_plus", *MULTIPL_E],
    ["humaneval_plus_tight", *[t + "_tight" for t in MULTIPL_E]],
]
HOURS = 5  # each sandbox's time limit


def skip_reason(manifest: dict) -> str | None:
    """Why the run gets no benchmarks, from its manifest alone (the final model is checked on Modal)."""
    settings = manifest.get("settings") or {}
    if settings.get("benchmarks", "auto") == "off":
        return "the run was launched with --benchmarks off"
    verifier_gpu = ((manifest.get("fixed") or {}).get("verifier_machine") or {}).get("gpu")
    if str(settings.get("gpu_type", "")).lower().startswith("cpu") or verifier_gpu == "none":
        return "a test run (--gpu-type cpu or --verifier-gpu none)"
    if (manifest.get("outcome") or {}).get("status") in (None, "not_scored"):
        return "the run was not scored"
    return None


def has_final_model(volume: str) -> bool:
    """Whether the run left a model to evaluate (eval.py starts by reading its config.json)."""
    try:
        return bool(modal.Volume.from_name(volume).listdir("/final_model/config.json"))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return False


def run_splits(name: str, source: str, tags: list[str], started: dict) -> list[Path]:
    """Start a sandbox for each split, wait until all have stopped and download their files (evals/run.py's
    start and watch). Returns the folders the files are in. `started` gets each sandbox as soon as it exists."""
    for tag, tasks in zip(tags, SPLITS):
        started[tag] = {}
        evals_run.start(argparse.Namespace(model=[f"{name}={source}"], suite="default", tasks=tasks, tag=tag, limit=None,
                                           batch_size=None, gpu="H100", hours=HOURS, dry_run=False), started[tag])
    for tag in tags:  # they run at once, so waiting for each in turn ends when the last one does
        evals_run.watch(argparse.Namespace(tag=tag))
    return [evals_run.OUT / tag for tag in tags]


def run_multipl_e(tags: list[str], started: dict) -> None:
    """Compile and execute generated MultiPL-E programs in CPU sandboxes (evals/multipl_e.py)."""
    code_tags = [tag for tag, split in zip(tags, SPLITS) if any(t.startswith("multipl_e_") for t in split)]
    if not code_tags:
        return
    started["multipl_e"] = {}
    rc = multipl_e.run_tags(code_tags, started["multipl_e"])
    if rc:
        raise RuntimeError(f"multipl_e exited with code {rc}")


def lookups() -> list[str]:
    """Get the two lookup files the combined score needs (GSM8K-Platinum's rows and the passage clusters) into
    evals/out/ when they are not there, as on a new launcher: from the evals volume if prepare.py has
    run in this Modal environment, else by running it (one CPU sandbox, a few minutes). Returns the files
    still missing. Without them a score still comes out, on the original GSM8K and with questions
    resampled one by one, which is not the published score."""
    out, missing = evals_run.OUT, lambda: [n for n in prepare.FILES if not (evals_run.OUT / n).exists()]
    if not missing():
        return []
    out.mkdir(parents=True, exist_ok=True)
    try:
        vol = evals_run.volume()
        for n in missing():
            part = out / f"{n}.part"
            with open(part, "wb") as f:
                vol.read_file_into_fileobj(f"/out/prepare/{n}", f)
            part.replace(out / n)
    except Exception:  # noqa: BLE001 - not on the volume yet: build them
        for part in out.glob("*.json.part"):
            part.unlink()
        try:
            prepare.main()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - the score below still comes out, and says what it lacks
            print(f"benchmarks: could not build the lookup files: {type(exc).__name__}: {exc}")
    return missing()


def run_gsm8k_platinum(folders: list[Path], map_path: Path | None = None) -> None:
    """Score GSM8K-Platinum from stored GSM8K samples if gsm8k_platinum_map.json is present."""
    mp = map_path or (evals_run.OUT / "gsm8k_platinum_map.json")
    if not mp.exists():
        return
    for folder, split in zip(folders, SPLITS):
        if "gsm8k_cot_number" in split:
            gsm8k_platinum.score_folder(folder, task="gsm8k_cot_number", map_path=mp)


def stop(started: dict) -> None:
    """Terminate the sandboxes this started that are still running."""
    for ids in started.values():
        for sandbox_id in ids.values():
            try:
                sandbox = modal.Sandbox.from_id(sandbox_id)
                if sandbox.poll() is None:
                    sandbox.terminate()
                    print(f"benchmarks: sandbox {sandbox_id} terminated")
            except Exception as exc:  # noqa: BLE001 - go on to the next one
                print(f"benchmarks: could not terminate sandbox {sandbox_id}: {exc}")


def results(name: str, folders: list[Path], dest: Path) -> dict:
    """Merge the splits' files into dest/<name>.json if every task has a result, copy MultiPL-E and
    GSM8K-Platinum results alongside it, and compute the combined score and summary."""
    problems = list(merge.merge(folders, dest, ORDER).get(name, ["no results file"]))
    models, me, plat = score.read(folders)
    tasks = models.get(name, {})  # each task's first result without an error
    me_tasks = (me.get(name) or {}).get("tasks", {})
    if me_tasks:
        (dest / f"{name}.multipl_e.json").write_text(json.dumps(me[name]))
    if name in plat:
        (dest / f"{name}.gsm8k_platinum.json").write_text(json.dumps(plat[name]))
    files = [json.loads(f.read_text()) for f in (Path(d) / f"{name}.json" for d in folders) if f.exists()]
    errors = {t: v["error"].strip().splitlines()[-1][:300]
              for d in files for t, v in d["tasks"].items() if "error" in v}
    log = {t: f"{Path(d).name}/{name}.log" for d, split in zip(folders, SPLITS) for t in split}

    scores = {}
    for t in ORDER:
        if t not in tasks:
            continue
        if t.startswith("multipl_e_"):
            if t in me_tasks:
                scores[t] = round(100 * float(me_tasks[t]["pass@1"]), 4)
        else:
            x = table.value(tasks[t], t)
            if x is not None:
                scores[t] = round(100 * x, 4)

    clusters_path = evals_run.OUT / "passage_clusters.json"
    clusters = json.loads(clusters_path.read_text()) if clusters_path.exists() else None
    combined_score = combined_se = groups = None
    if name in models:
        names, items, P, D = score.tables({name: tasks}, me, plat, n_draws=2000, clusters=clusters)
        if names:
            C, CD = score.combined(items, P), score.combined(items, D)
            combined_score = round(float(C[0]), 2)
            combined_se = round(float(CD[:, 0].std()), 2)
            groups = {g: round(float(score.combined(items, P, g)[0] / (score.GROUPS[g][0] / 100)), 2)
                      for g in score.GROUPS}
        elif not problems and score.parts(tasks, me.get(name), "multipl_e") is None:
            problems.append("missing multipl_e execution results")

    return {"combined": combined_score, "combined_se": combined_se, "groups": groups,
            "gsm8k": "platinum" if name in plat else "original", "scores": scores,
            "failed": {t: errors.get(t, f"not run, or its sandbox stopped first (evals/out/{log.get(t)})")
                       for t in ORDER if t not in tasks},
            "h100_hours": round(sum(merge.seconds(d) for d in files) / 3600, 2),
            "results": None if problems else f"{name}.json", "problems": problems}


def record(run_dir: Path, entry: dict) -> None:
    """The manifest's "benchmarks" entry; nothing else in it changes."""
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["benchmarks"] = entry | {"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(manifest, indent=2))


def headline(entry: dict, run_dir: Path) -> str:
    again = f"uv run python -m pretrainbench.benchmarks {run_dir.name}"
    if entry["status"] == "skipped":
        return f"skipped: {entry['reason']}"
    if entry["status"] == "done":
        return f"combined {entry['combined']}, {entry['h100_hours']} H100-hours; results in {run_dir / 'benchmarks'}"
    if entry["status"] == "incomplete":
        return (f"incomplete ({'; '.join(entry['problems'])}); what finished is in {run_dir / 'benchmarks'}; "
                f"to finish: {again}")
    return f"{entry['status']} ({entry['error']}); no sandbox of it is left running; to try again: {again}"


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_id")
    p.add_argument("--force", action="store_true", help="run even where the manifest says to skip (launched with "
                   "--benchmarks off, a test run, or not scored, as for a run scored since by pretrainbench.rescore)")
    p.add_argument("--dry-run", action="store_true", help="print the plan; nothing on Modal")
    args = p.parse_args(argv)
    run_dir = RUNS / args.run_id
    if not (run_dir / "manifest.json").exists():  # the launcher stopped before the run began
        print(f"benchmarks: skipped: no {run_dir / 'manifest.json'}")
        return 0
    manifest = json.loads((run_dir / "manifest.json").read_text())
    name, volume = manifest.get("experiment") or args.run_id, manifest["volume"]
    source, tags = f"modal:{volume}/final_model", [f"{args.run_id}-{part}" for part in "abcd"]
    reason = None if args.force else skip_reason(manifest)
    if args.dry_run:
        print(f"benchmarks for {name} from {source}: {len(ORDER)} tasks in {len(SPLITS)} sandboxes")
        for tag, tasks in zip(tags, SPLITS):
            print(f"  {tag}: {', '.join(tasks)}")
        print(f"skipped: {reason}" if reason else "would run, if the volume has a final model")
        return 0
    for sig in (signal.SIGTERM, signal.SIGHUP):  # like Ctrl-C: the sandboxes are stopped before it exits
        signal.signal(sig, _interrupt)
    started: dict = {}
    entry = {"model": name, "tags": tags}
    try:
        reason = reason or (None if has_final_model(volume) else f"no final model in {volume}")
        if reason:
            entry = {"status": "skipped", "reason": reason}
        else:
            print(f"benchmarks: {name} from {source}, in {len(SPLITS)} H100 sandboxes")
            dest = run_dir / "benchmarks"
            folders = run_splits(name, source, tags, started)
            has_me = any(
                t.startswith("multipl_e_") and "error" not in v
                for d in folders
                for f in [d / f"{name}.json"]
                if f.exists()
                for t, v in json.loads(f.read_text()).get("tasks", {}).items()
            )
            if has_me:
                run_multipl_e(tags, started)
            without = lookups()
            if without:
                print(f"benchmarks: scoring without {', '.join(without)}: not the published score "
                      "(uv run python evals/prepare.py makes them)")
            run_gsm8k_platinum(folders)
            summary = {"model": name, "source": source, "suite": "default", "tags": tags, "lookups_missing": without,
                       "test_bpb": (manifest.get("outcome") or {}).get("test_bpb"),
                       **results(name, folders, dest)}
            (dest / "summary.json").write_text(json.dumps(summary, indent=2))
            entry |= {"status": "incomplete" if summary["problems"] else "done", "summary": "benchmarks/summary.json",
                      "results": summary["results"] and f"benchmarks/{summary['results']}",
                      **{k: summary[k] for k in ("combined", "h100_hours", "problems")}}
    except (Exception, SystemExit, KeyboardInterrupt) as exc:  # noqa: BLE001 - evals/run.py raises SystemExit too
        _ignore_signals()  # nothing may cut the cleanup short
        stop(started)
        interrupted = isinstance(exc, KeyboardInterrupt)  # Ctrl-C, or SIGTERM or SIGHUP through _interrupt
        entry |= {"status": "stopped" if interrupted else "failed",
                  "error": (str(exc) or "Ctrl-C") if interrupted else f"{type(exc).__name__}: {exc}"[:1000]}
    _ignore_signals()
    record(run_dir, entry)
    print(f"benchmarks: {headline(entry, run_dir)}")
    return {"done": 0, "skipped": 0, "stopped": 130}.get(entry["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
