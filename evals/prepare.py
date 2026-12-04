"""Two small lookup files the combined score needs, built once in a CPU sandbox on Modal and saved in evals/out/:

    uv run python evals/prepare.py

- gsm8k_platinum_map.json (for gsm8k_platinum.py): which of GSM8K's 1,319 test questions GSM8K-Platinum
  (madrylab/gsm8k-platinum) keeps, with its answer and the original one for each.
- passage_clusters.json (for score.py --clusters): for each of the 1,000 scored questions of DROP, SQuAD and
  CoQA, in the order olmes.py scores them, the text it shares with other questions: DROP's passage, SQuAD's
  article, CoQA's story (the first 200 characters of its prompt). Passages are stored as hashes.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as evals_run  # noqa: E402

FILES = ("gsm8k_platinum_map.json", "passage_clusters.json")
INNER = r'''
import hashlib, json, os, random, sys
sys.path.insert(0, "/opt/evals")
import datasets
from huggingface_hub import dataset_info
import olmes
os.makedirs("/vol/out/prepare", exist_ok=True)

orig = list(datasets.load_dataset("openai/gsm8k", "main", split="test"))
plat = datasets.load_dataset("madrylab/gsm8k-platinum", "main")
rows = list(plat[list(plat)[0]])
number = lambda a: a.split("####")[-1].strip().replace(",", "")
position = {r["question"].strip(): i for i, r in enumerate(orig)}
out = {"platinum_revision": dataset_info("madrylab/gsm8k-platinum").sha,
       "gsm8k_revision": dataset_info("openai/gsm8k").sha,
       "n_original": len(orig), "n_platinum": len(rows), "unmatched": 0, "kept": {}}
for r in rows:
    i = position.get(r["question"].strip())
    if i is None:
        out["unmatched"] += 1
    else:
        out["kept"][i] = {"answer": number(r["answer"]), "original_answer": number(orig[i]["answer"]), "status": r.get("cleaning_status")}
out["changed"] = {i: v for i, v in out["kept"].items() if v["answer"] != v["original_answer"]}
print("GSM8K-Platinum:", len(out["kept"]), "of", len(orig), "questions kept,", len(out["changed"]), "answers changed,",
      out["unmatched"], "of its rows not found in GSM8K", flush=True)
json.dump(out, open("/vol/out/prepare/gsm8k_platinum_map.json", "w"))

h = lambda s: hashlib.sha1(s.encode()).hexdigest()[:12]
KEY = {"drop": lambda d: h(d["passage_original"].strip()), "squad": lambda d: d["title_original"],
       "coqa": lambda d: h(d["query_original"][:200])}
out = {}
for task, key in KEY.items():
    spec, raw = olmes.SPECS[task], olmes.load_rows(task)
    rows = random.Random(1234).sample(raw, spec["sample"]) if len(raw) > spec["sample"] else raw   # as olmes.run draws them
    out[task] = {"revision": dataset_info(spec["data"][0]).sha,
                 "rows": [{"index": d["_index"], "cluster": key(d)} for d in rows]}
    print(task, len(rows), "questions in", len({r["cluster"] for r in out[task]["rows"]}), "clusters", flush=True)
json.dump(out, open("/vol/out/prepare/passage_clusters.json", "w"))
'''


def main() -> int:
    import modal
    from pretrainbench.launch import load_dotenv
    load_dotenv(evals_run.ROOT / ".env")
    app = modal.App.lookup(evals_run.APP, create_if_missing=True)
    vol = evals_run.volume()
    sb = modal.Sandbox.create(evals_run.PY, "-c", INNER, app=app, image=evals_run.build_image(app), cpu=2, memory=8192,
                              timeout=1800, volumes={"/vol": vol})
    for line in sb.stdout:
        print(line, end="", flush=True)
    sb.wait()
    if sb.returncode:
        print(sb.stderr.read()[-3000:])
        return sb.returncode
    evals_run.OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        with open(evals_run.OUT / name, "wb") as f:
            vol.read_file_into_fileobj(f"/out/prepare/{name}", f)
        print("saved", evals_run.OUT / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
