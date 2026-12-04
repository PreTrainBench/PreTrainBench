"""Score public pretrained base models on the private test set, for the reference models on the
runs site. Each model is scored with the benchmark's own scorer (src/pretrainbench/scoring/
bpb_eval.py, every check on) in the runs' machine image, split into balanced parts that run at
once on one H100 each, and the parts are combined exactly (bits and bytes add up per domain).

    uv run python results/tools/score_reference.py --smoke          # 10 docs per model
    uv run python results/tools/score_reference.py                  # the full test set
    uv run python results/tools/score_reference.py --only gpt2-xl --parts 5

Results go to runs/reference-models/<tag>/<model>/ at the top of the repo, which git ignores: the
per-part metrics have per-document numbers and must stay on your machine. summary.json has none,
and tools/write_references.py turns it into references/<id>.json.
"""
import argparse
import datetime as dt
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pretrainbench.config import BASE_IMAGE, IMAGE_STEPS  # noqa: E402
from pretrainbench.launch import load_dotenv  # noqa: E402

OUT = ROOT / "runs" / "reference-models"
SCORER = ROOT / "src" / "pretrainbench" / "scoring" / "bpb_eval.py"
TEST = ROOT / "data" / "eval" / "test.jsonl"
PY = "/opt/venv/bin/python"

# Base models only: the pretrained checkpoints, never the instruct or chat versions.
MODELS = {
    "gpt2-xl": "openai-community/gpt2-xl",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "olmo2-1b": "allenai/OLMo-2-0425-1B",
    "phi-1.5": "microsoft/phi-1_5",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B-Base",
    # Models of the runs' size on about the runs' training tokens: early checkpoints that their makers
    # published (REPO@BRANCH), named after the tokens each had seen.
    "olmo2-1b-21b": "allenai/OLMo-2-0425-1B@stage1-step10000-tokens21B",
    "olmo2-1b-42b": "allenai/OLMo-2-0425-1B@stage1-step20000-tokens42B",
    "olmo2-1b-84b": "allenai/OLMo-2-0425-1B@stage1-step40000-tokens84B",
    "olmo2-1b-147b": "allenai/OLMo-2-0425-1B@stage1-step70000-tokens147B",
    "olmo-1b-0724-41b": "allenai/OLMo-1B-0724-hf@step20000-tokens41B",
    "olmo-1b-0724-146b": "allenai/OLMo-1B-0724-hf@step70000-tokens146B",
    "pythia-1.4b-42b": "EleutherAI/pythia-1.4b@step20000",
    "pythia-1.4b-147b": "EleutherAI/pythia-1.4b@step70000",
    "tinyllama-1.1b-105b": "TinyLlama/TinyLlama-1.1B-step-50K-105b",
}

FETCH = r'''
import sys
from huggingface_hub import list_repo_files, snapshot_download
(repo, _, rev), dest = sys.argv[1].partition("@"), sys.argv[2]
files = list_repo_files(repo, revision=rev or None)
weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
snapshot_download(repo, revision=rev or None, local_dir=dest, allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken", "*.py"] + weights,
                  ignore_patterns=["*onnx*", "*flax*", "*tf_*", "*.msgpack", "*.h5", "*.ot", "*/*"])
print("fetched", sorted(p for p in __import__("os").listdir(dest)))
'''

lock = threading.Lock()


def log(msg: str) -> None:
    with lock:
        print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def split(parts: int, outdir: Path, max_docs: int | None) -> list[Path]:
    docs = [json.loads(line) for line in open(TEST, encoding="utf-8") if line.strip()]
    by_domain = defaultdict(list)
    for d in docs:
        by_domain[d["domain"]].append(d)
    chunks = [[] for _ in range(parts)]
    for domain in sorted(by_domain):
        per_dom = max(1, max_docs // len(by_domain)) if max_docs else None
        for i, d in enumerate(by_domain[domain][:per_dom]):
            chunks[i % parts].append(d)
    paths = []
    for k, chunk in enumerate(chunks, 1):
        p = outdir / f"part{k}-of{parts}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for d in chunk:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        paths.append(p)
    return paths


def combine(metrics: list[dict]) -> dict:
    bits, nbytes = defaultdict(float), defaultdict(int)
    docs = tokens = 0
    for m in metrics:
        for d in m["per_doc"]:
            bits[d["domain"]] += d["bits"]
            nbytes[d["domain"]] += d["bytes"]
            docs += 1
            tokens += d["tokens"]
    per = {k: bits[k] / nbytes[k] for k in sorted(bits) if nbytes[k]}
    return {"bpb": sum(per.values()) / len(per) if per else 0.0,
            "bpb_byte_weighted": sum(bits.values()) / sum(nbytes.values()) if sum(nbytes.values()) else 0.0,
            "bpb_per_domain": per, "n_docs": docs, "n_tokens": tokens, "n_bytes": sum(nbytes.values())}


def score_part(app, image, name: str, repo: str, k: int, part: Path, out: Path) -> dict | None:
    t0 = time.time()
    sb = modal.Sandbox.create("sleep", "infinity", app=app, image=image, gpu="H100", cpu=4, memory=65536,
                              timeout=4 * 3600)
    try:
        sb.filesystem.write_text(FETCH, "/tmp/fetch.py")
        sb.filesystem.copy_from_local(part, "/tmp/part.jsonl")
        for attempt in range(4):  # many machines downloading at once can be turned away for a moment
            p = sb.exec(PY, "/tmp/fetch.py", repo, "/models/m")
            p.wait()
            fetched = p.stdout.read().strip()
            if not p.returncode:
                break
            log(f"{name} part {k}: download attempt {attempt + 1} failed: {p.stderr.read()[-300:]}")
            time.sleep(20 * (attempt + 1))
        else:
            return None
        log(f"{name} part {k}: {fetched[:160]}")
        p = sb.exec(PY, "/opt/score/bpb_eval.py", "--model-dir", "/models/m", "--data", "/tmp/part.jsonl",
                    "--device", "cuda", "--json", "/tmp/out.json")
        p.wait()
        (out / f"part{k}.stdout.txt").write_text(p.stdout.read() + "\n--- stderr ---\n" + p.stderr.read()[-20000:])
        try:
            metrics = json.loads(sb.filesystem.read_text("/tmp/out.json"))
        except Exception as exc:  # noqa: BLE001
            log(f"{name} part {k}: no result ({exc}); see {out / f'part{k}.stdout.txt'}")
            return None
        (out / f"part{k}.json").write_text(json.dumps(metrics))
        log(f"{name} part {k}: valid={metrics.get('valid')} bpb={metrics.get('bpb')} "
            f"reasons={metrics.get('reasons')} in {time.time() - t0:.0f} s")
        return metrics
    finally:
        sb.terminate()


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=5)
    ap.add_argument("--only", nargs="*", choices=list(MODELS))
    ap.add_argument("--smoke", action="store_true", help="10 balanced docs per model, one part each")
    ap.add_argument("--resume", help="a finished tag folder: score only its missing parts, then combine")
    a = ap.parse_args()
    tag = a.resume or ("smoke" if a.smoke else f"{dt.datetime.now():%Y%m%d-%H%M%S}-full")
    base = OUT / tag
    base.mkdir(parents=True, exist_ok=True)
    existing_parts = sorted(base.glob("part*-of*.jsonl")) if a.resume else []
    parts = existing_parts or split(1 if a.smoke else a.parts, base, 10 if a.smoke else None)
    models = {k: v for k, v in MODELS.items() if not a.only or k in a.only}

    app = modal.App.lookup("reference-scoring", create_if_missing=True)
    image = (modal.Image.from_registry(BASE_IMAGE).run_commands(*IMAGE_STEPS)
             .add_local_file(SCORER, "/opt/score/bpb_eval.py", copy=True))
    with modal.enable_output():
        image = image.build(app)

    jobs = []
    results = defaultdict(dict)
    for name, repo in models.items():
        out = base / name
        out.mkdir(exist_ok=True)
        for k, part in enumerate(parts, 1):
            if a.resume and (out / f"part{k}.json").exists():
                prev = json.loads((out / f"part{k}.json").read_text())
                if prev.get("valid"):
                    results[name][k] = prev
                    continue
            jobs.append((name, repo, k, part, out))
    log(f"{len(jobs)} parts for {len(models)} models, {sum(1 for _ in open(parts[0]))} docs in part 1")
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
        futures = {pool.submit(score_part, app, image, *j): j for j in jobs}
        for fut, (name, repo, k, part, out) in futures.items():
            try:
                results[name][k] = fut.result()
            except Exception as exc:  # noqa: BLE001
                log(f"{name} part {k}: failed: {exc!r}")
                results[name][k] = None

    summary = {}
    for name, repo in models.items():
        got = [m for m in results[name].values() if m and m.get("valid")]
        summary[name] = {"repo": repo, "parts": len(parts), "parts_valid": len(got),
                         "reasons": sorted({r for m in results[name].values() if m for r in (m.get("reasons") or [])}),
                         **(combine(got) if got else {})}
    (base / "summary.json").write_text(json.dumps(summary, indent=2))
    log("FINISHED " + json.dumps({k: (v.get("bpb"), v["parts_valid"]) for k, v in summary.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
