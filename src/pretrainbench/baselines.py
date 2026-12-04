"""Reference points: published base models scored on the held-out set, the same way a run is.

    uv run python -m pretrainbench.baselines --list                      # the models
    uv run python -m pretrainbench.baselines qwen3.5-0.8b olmo3-7b       # score some of them
    uv run python -m pretrainbench.baselines all

Each model gets its own Modal sandbox on the verifier's image and machine size, downloads the
checkpoint (latest, or a named training checkpoint) from Hugging Face and runs the run's scorer (bpb_eval.py) on
data/eval/test.jsonl with every check. Results go to runs/baselines/<eval set>/<name>.json, with
the revision scored. Only models published before the eval set's text was written are listed, so
none can have trained on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pretrainbench.config import BASE_IMAGE, IMAGE_STEPS, VERIFIER_CPUS, VERIFIER_MEMORY_GB
from pretrainbench.launch import ROOT, RUNS, SCORER, load_dotenv

APP = "pretrainbench-baselines"
EVAL_DATA = ROOT / "data" / "eval" / "test.jsonl"
# The base image's transformers predates these architectures (Qwen3.5, Gemma 4, LFM2.5, OLMo 3).
TRANSFORMERS = "transformers==5.18.0"

# name: (Hugging Face repo, revision or None for the latest, GPU, training tokens, active parameters).
# All fit one H100. Training tokens are as published on the
# model card (None: not published); active parameters only for mixture-of-experts models (else
# the scorer's parameter count is used). Training compute is 6 x parameters x tokens.
OLMO3_7B_TOKENS_PER_STEP = 1024 * 4096  # 5.93T tokens over 1,413,814 stage-1 steps
MODELS = {
    "nanowhale-100m": ("HuggingFaceTB/nanowhale-100m-base", None, "H100!", 2.6e9, None),
    "lfm2.5-230m": ("LiquidAI/LFM2.5-230M-Base", None, "H100!", 28e12, None),
    "lfm2.5-350m": ("LiquidAI/LFM2.5-350M-Base", None, "H100!", 28e12, None),
    "qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B-Base", None, "H100!", None, None),
    "lfm2.5-1.2b": ("LiquidAI/LFM2.5-1.2B-Base", None, "H100!", 28e12, None),
    "qwen3.5-2b": ("Qwen/Qwen3.5-2B-Base", None, "H100!", None, None),
    "smollm3-3b": ("HuggingFaceTB/SmolLM3-3B-Base", None, "H100!", 11.2e12, None),
    "granite4.1-3b": ("ibm-granite/granite-4.1-3b-base", None, "H100!", 15e12, None),
    "qwen3.5-4b": ("Qwen/Qwen3.5-4B-Base", None, "H100!", None, None),
    "olmo3-7b": ("allenai/Olmo-3-1025-7B", None, "H100!", 6.13e12, None),  # 5.93T + 100B mid + 100B long context
    "granite4.1-8b": ("ibm-granite/granite-4.1-8b-base", None, "H100!", 15e12, None),
    "lfm2.5-8b-a1b": ("LiquidAI/LFM2.5-8B-A1B-Base", None, "H100!", 38e12, 1.5e9),
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B-Base", None, "H100!", None, None),
}
# Marin's Delphi scaling suite: one recipe, each a finished run, the lowest-loss model of each compute
# budget (the name is Delphi's own budget; ours comes out lower, as 6 x parameters x tokens).
for budget, repo, tokens in (
    ("3e18", "delphi-3e18-358Mparams-1.6Btokens", 1576304640),
    ("9e18", "delphi-9e18-550Mparams-2.9Btokens", 2904358912),
    ("1.8e19", "delphi-2e19-837Mparams-3.6Btokens", 3612672000),
    ("3e19", "delphi-3e19-669Mparams-7.8Btokens", 7787380736),
    ("9e19", "delphi-9e19-998Mparams-14.9Btokens", 14947975168),
    ("1.8e20", "delphi-2e20-1.9Bparams-14.8Btokens", 14805106688),
    ("3e20", "delphi-3e20-1.9Bparams-24.7Btokens", 24675090432),
    ("1e21", "delphi-1e21-3.4Bparams-46.3Btokens", 46.26e9),
    ("1e22", "delphi-1e22-9.7Bparams-160Btokens", 160.37e9),
):
    MODELS[f"delphi-{budget}"] = (f"marin-community/{repo}", None, "H100!", tokens, None)
# OLMo 3 7B part-way through pretraining, near the token counts a run reaches. These are
# mid-schedule checkpoints (learning rate not decayed), so they understate a finished run.
for step in (1000, 2000, 4000, 8000, 16000):
    MODELS[f"olmo3-7b-step{step}"] = ("allenai/Olmo-3-1025-7B", f"stage1-step{step}", "H100!",
                                      step * OLMO3_7B_TOKENS_PER_STEP, None)

SCRIPT = """set -euo pipefail
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("{repo}", revision="{revision}", local_dir="/model",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.py", "*.jinja"])
EOF
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python /scorer/bpb_eval.py --model-dir /model --data /scorer/test.jsonl --json /tmp/result.json >&2 || true
cat /tmp/result.json
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(name: str, out_dir: Path) -> dict:
    import modal
    from huggingface_hub import HfApi

    repo, ref, gpu, tokens, active = MODELS[name]
    revision = HfApi().model_info(repo, revision=ref).sha
    image = (modal.Image.from_registry(BASE_IMAGE).run_commands(*IMAGE_STEPS)
             .run_commands(f"uv pip install --python /opt/venv/bin/python --no-cache {TRANSFORMERS}")
             .add_local_file(SCORER, "/scorer/bpb_eval.py").add_local_file(EVAL_DATA, "/scorer/test.jsonl"))
    app = modal.App.lookup(APP, create_if_missing=True)
    sb = modal.Sandbox.create("bash", "-c", SCRIPT.format(repo=repo, revision=revision), app=app, image=image,
                              gpu=gpu, cpu=VERIFIER_CPUS, memory=VERIFIER_MEMORY_GB * 1024, timeout=6 * 3600)
    sb.wait(raise_on_termination=False)
    stdout, stderr = sb.stdout.read(), sb.stderr.read()
    (out_dir / f"{name}.log").write_text(stderr)
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        result = {"valid": False, "reasons": [f"no result (exit {sb.returncode}); see {name}.log"]}
    params = active or result.get("params")
    result["baseline"] = {"name": name, "repo": repo, "ref": ref, "revision": revision, "gpu": gpu,
                          "training_tokens": tokens, "active_params": active,
                          "training_flops": 6 * params * tokens if params and tokens else None,
                          "transformers": TRANSFORMERS, "eval_data_sha256": sha256(EVAL_DATA)}
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help=f"model names, or all: {', '.join(MODELS)}")
    p.add_argument("--list", action="store_true", help="list the models and exit")
    args = p.parse_args(argv)
    if args.list or not args.names:
        for name, (repo, ref, gpu, tokens, active) in MODELS.items():
            print(f"{name:<24} {repo + ('@' + ref if ref else ''):<52} {gpu:<6} "
                  f"{f'{tokens:.3g} tokens' if tokens else 'tokens not published'}")
        return 0
    names = list(MODELS) if args.names == ["all"] else args.names
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        p.error(f"unknown model(s): {', '.join(unknown)}")
    eval_set = json.loads((EVAL_DATA.parent / "manifest.json").read_text())["source"].split("/")[-1]
    out_dir = RUNS / "baselines" / eval_set
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(names)) as pool:
        results = dict(zip(names, pool.map(lambda n: score(n, out_dir), names)))
    for name, r in results.items():
        flops = r["baseline"]["training_flops"]
        print(f"{name:<24} " + (f"bpb {r['bpb']:.4f}  ({r.get('params', 0) / 1e9:.2f}B params, "
                                f"{f'{flops:.2g}' if flops else '?'} FLOPs, context {r.get('context_length')})"
                                if r.get("valid") else "INVALID: " + "; ".join(r.get("reasons", []))))
    print(f"results in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
