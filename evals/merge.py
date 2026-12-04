"""Merge a model's results from several sandboxes into one file per model: tasks combined in the
suite's order, seconds summed.

    uv run python evals/merge.py evals/out/TAG-a evals/out/TAG-b ... --to evals/results/DATE

For a model whose tasks were split over sandboxes so they finish sooner (one tag per split, the same
model name in each). A model is written only when it has every task of the suite, each run in full,
and its sandboxes agree on the decoder check; anything else is reported and left out. A task in two
files is taken from the first folder given, and a task outside the suite is dropped.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "sandbox"))
from tasks import SUITES  # noqa: E402


def merge(folders, to, order) -> dict[str, list[str]]:
    """Write to/NAME.json for each model in the folders that has every task in `order`. Returns each
    model's problems, empty for the models written (pretrainbench.benchmarks uses this too)."""
    parts = {}
    for folder in map(Path, folders):
        for f in sorted(folder.glob("*.json")):
            if f.name.endswith((".multipl_e.json", ".gsm8k_platinum.json")):
                continue
            d = json.loads(f.read_text())
            if "tasks" in d:
                parts.setdefault(f.stem, []).append((f, d))
    dest, report = Path(to), {}
    dest.mkdir(parents=True, exist_ok=True)
    for name, files in sorted(parts.items()):
        tasks, problems, total_seconds = {}, [], 0
        for f, d in files:
            kept, dup_seconds = 0, 0
            for t, v in d["tasks"].items():
                if "error" in v or t not in order:
                    continue
                if v.get("limit"):
                    problems.append(f"{t} was run with --limit in {f}")
                if t not in tasks:
                    tasks[t] = v  # in two files (a sandbox stopped a task late): the first one given wins
                    kept += 1
                else:
                    dup_seconds += v.get("seconds", 0)
            if kept:
                total_seconds += max(0, seconds(d) - dup_seconds)
        missing = [t for t in order if t not in tasks]
        if missing:
            problems.append(f"missing {', '.join(missing)}")
        for key in ("start_token_id", "lm_eval"):  # one model, one scorer version
            if len({json.dumps(d.get(key)) for _, d in files}) > 1:
                problems.append(f"{key} differs between files")
        checks = sorted({d["decode_check"] for _, d in files if d.get("decode_check")})
        if len(checks) > 1:
            problems.append(f"decoder checks differ: {checks}")
        report[name] = problems
        if problems:
            print(f"{name}: NOT WRITTEN: " + "; ".join(problems))
            continue
        first = files[0][1]
        out = {"model": first["model"], "start_token_id": first["start_token_id"], "lm_eval": first["lm_eval"],
               "meta": [m for _, d in files for m in d.get("meta", [])],  # every sandbox's run metadata
               "tasks": {t: tasks[t] for t in order}, **({"decode_check": checks[0]} if checks else {}),
               "seconds": total_seconds}
        (dest / f"{name}.json").write_text(json.dumps(out, default=str))
        print(f"{name}: {len(order)} tasks from {len(files)} file{'s' if len(files) > 1 else ''}, {out['seconds']} s")
    return report


def seconds(d: dict) -> int:
    """One sandbox's time on its tasks; a sandbox stopped before the end never wrote its total."""
    return d.get("seconds") or sum(v.get("seconds", 0) for v in d["tasks"].values())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="evals/out/TAG folders, one per sandbox split")
    ap.add_argument("--to", required=True, help="results folder to write NAME.json into")
    ap.add_argument("--suite", default="default", choices=list(SUITES))
    ap.add_argument("--without", nargs="*", default=[], help="suite tasks that were not run")
    a = ap.parse_args()
    report = merge(a.folders, a.to, [t for t in SUITES[a.suite] if t not in a.without])
    return 1 if any(report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
