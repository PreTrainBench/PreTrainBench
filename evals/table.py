"""One markdown table from results files: a row per task, a column per model, and the chance score.

    uv run python evals/table.py evals/out/TAG [more folders or JSON files ...]

A model is named after its file, so the same model's results from several tags merge (for a model
that was finished in a second sandbox); when two files have the same task, the first one given wins. A folder's test_bpb.json, if any,
adds a row of PreTrainBench test bits per byte. Cells marked * were run with --limit. The combined
score, with its uncertainty, is evals/score.py's.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "sandbox"))
from tasks import TASKS, WEIGHTS  # noqa: E402


def load(paths):
    models, bpb = {}, {}
    for p in map(Path, paths):
        for f in sorted(p.glob("*.json")) if p.is_dir() else [p]:
            d = json.loads(f.read_text())
            if f.name == "test_bpb.json":
                bpb.update(d)
            elif "tasks" in d and not f.name.endswith(".multipl_e.json"):  # multipl_e.py's outcomes, read by score.py
                tasks = models.setdefault(f.stem, {})
                for t, v in d["tasks"].items():
                    if "error" not in v and t not in tasks:
                        tasks[t] = v
    return models, bpb


def value(entry, task):
    if not entry:
        return None
    return (entry["results"].get(task) or {}).get(TASKS[task]["metric"])


def cell(entry, task):
    x = value(entry, task)
    if x is None:
        return ""
    s = f"{100 * x:.1f}"
    return s + ("*" if entry.get("limit") else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="results folders or JSON files")
    ap.add_argument("--order", help="comma-separated model names (default: test_bpb.json's order, then the rest)")
    a = ap.parse_args()
    models, bpb = load(a.paths)
    names = a.order.split(",") if a.order else [m for m in bpb if m in models] + [m for m in models if m not in bpb]
    lines = ["| Task | Weight | Chance | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 3)]
    if bpb:
        lines.append("| *PreTrainBench test BPB* | | | " + " | ".join(
            f"*{bpb[m]:.3f}*" if m in bpb else "" for m in names) + " |")
    for task, t in TASKS.items():
        cells = [cell(models.get(m, {}).get(task), task) for m in names]
        if any(cells):
            w = f"{WEIGHTS[task]:.3g}%" if task in WEIGHTS else ""
            lines.append(f"| {t['label']} | {w} | {t['chance']} | " + " | ".join(cells) + " |")
    lines += ["", "Probability given to the correct answer among the choices (%), which moves before accuracy does:",
              "", "| Task | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for task, t in TASKS.items():
        cells = []
        for m in names:
            c = (models.get(m, {}).get(task) or {}).get("continuous")
            cells.append(f"{100 * c['p_correct']:.1f}" if isinstance(c, dict) and c.get("p_correct") is not None else "")
        if any(cells):
            lines.append(f"| {t['label']} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    missing = {m: [t for t in TASKS if t not in models.get(m, {})] for m in names}
    missing = {m: v for m, v in missing.items() if v}
    if missing:
        print("\nnot run or failed:", json.dumps(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
