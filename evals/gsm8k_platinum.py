"""GSM8K-Platinum from stored GSM8K answers: the same test questions without the 110 that
madrylab/gsm8k-platinum removed as flawed, and with its 10 corrected answers.

    uv run python evals/gsm8k_platinum.py evals/out/TAG [--task gsm8k_cot_number]

Reads each model's <name>.samples.jsonl.gz (what the answer filter extracted for every question) and
evals/out/gsm8k_platinum_map.json (evals/prepare.py makes it), and writes
<name>.gsm8k_platinum.json: the per-question scores on the 1,209 kept questions, in the original order.
"""
import argparse
import gzip
import json
from pathlib import Path


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return False


def score_folder(folder: Path, task: str = "gsm8k_cot_number", map_path: Path | None = None) -> list[Path]:
    folder = Path(folder)
    mp = Path(map_path) if map_path else folder.parent / "gsm8k_platinum_map.json"
    m = json.loads(mp.read_text())
    kept = {int(i): v for i, v in m["kept"].items()}
    written = []
    for f in sorted(folder.glob("*.samples.jsonl.gz")):
        rows = None
        for line in gzip.open(f, "rt"):
            rec = json.loads(line)
            if rec["task"] == task and rec.get("limit") is None:
                rows = rec["raw"][task]
        if rows is None or len(rows) != m["n_original"]:
            print("no full", task, "in", f.name)
            continue
        by_id = {int(r["id"]): r for r in rows}
        scores, moved = [], 0
        for i in sorted(kept):
            r = by_id[i]
            s = float(same(r["extracted"], kept[i]["answer"]))
            moved += s != float(r["score"])
            scores.append(s)
        name = f.name.removesuffix(".samples.jsonl.gz")
        original = sum(float(r["score"]) for r in rows) / len(rows)
        out = {"task": task, "platinum_revision": m["platinum_revision"], "n": len(scores), "acc": sum(scores) / len(scores),
               "original_acc": original, "scores_changed_by_relabel_or_format": moved, "per_question": scores}
        dest = folder / f"{name}.gsm8k_platinum.json"
        dest.write_text(json.dumps(out))
        written.append(dest)
        print(f"{name}: GSM8K {100 * original:.2f}% of 1,319 -> Platinum {100 * out['acc']:.2f}% of {len(scores)} ({moved} scores changed)")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--task", default="gsm8k_cot_number")
    ap.add_argument("--map", dest="map_path", help="path to gsm8k_platinum_map.json (default: <folder>/../gsm8k_platinum_map.json)")
    a = ap.parse_args()
    score_folder(Path(a.folder), a.task, Path(a.map_path) if a.map_path else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
