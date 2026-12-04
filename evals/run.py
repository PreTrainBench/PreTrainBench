"""Few-shot benchmarks (lm-eval) for PreTrainBench models on Modal: one GPU sandbox per model, all at once.

    uv run python evals/run.py prepare                          # once: GSM-Symbolic, which lm-eval lacks
    uv run python evals/run.py start --model fable=runs/1026-160359-fd7d/final_model --model qwen2.5-1.5b
    uv run python evals/run.py watch TAG                        # progress; results to evals/out/TAG/ at the end
    uv run python evals/table.py evals/out/TAG                  # the table

A model is NAME=SOURCE (or just SOURCE, named after it) where SOURCE is
  - a local folder, such as a run's final_model: uploaded to the evals volume once, then mounted
  - modal:VOLUME/PATH: a folder in a Modal volume, such as a run's, mounted read-only
  - a Hugging Face repo id, downloaded in the sandbox (public models only: no token goes there)
  - one of the reference models below, by name
Each sandbox works through its task list on its own and stops when done, so nothing is lost if this
machine goes away. Results go to the evals volume under out/TAG/; starting again with the same --tag
skips the tasks a model has already finished.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE / "sandbox"))
from pretrainbench.config import BASE_IMAGE, IMAGE_STEPS  # noqa: E402
from pretrainbench.launch import load_dotenv  # noqa: E402
from tasks import SUITES, TASKS  # noqa: E402

APP = "pretrainbench-evals"
VOLUME = "pretrainbench-evals"  # data/, models/<name>/ (uploaded local models), out/<tag>/ (results)
OUT = HERE / "out"  # git ignores it
PY = "/opt/venv/bin/python"

# Base models of about the size PreTrainBench runs reach (the pretrained checkpoints, not instruct)
REFERENCE = {
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
    "olmo2-1b": "allenai/OLMo-2-0425-1B",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "phi-1.5": "microsoft/phi-1_5",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B-Base",
    "olmicro-275m": "allenai/olmicro-275m-base",
    "olmicro-450m": "allenai/olmicro-450m-base",
    "olmicro-810m": "allenai/olmicro-810m-base",
    "olmicro-1.4b": "allenai/olmicro-1.4b-base",
    "olmicro-2.7b": "allenai/olmicro-2.7b-base",
    # Early checkpoints their makers published, named after the tokens each had seen: models of the
    # runs' size on about the runs' training tokens. OLMo 2 1B at 147B is about the FLOPs of the
    # 48-GPU Opus run (1102-015225-da6a).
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
# Models trained without a BOS token (NoPE / hybrid) where prepending EOS at position 0 breaks generation.
NO_START_TOKEN = {"olmicro-275m", "olmicro-450m", "olmicro-810m", "olmicro-1.4b", "olmicro-2.7b"}


def log(msg: str) -> None:
    print(f"{dt.datetime.now():%H:%M:%S} {msg}", flush=True)


def volume():
    return modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)


# ---- prepare: data no lm-eval task fetches ----

def prepare(a) -> int:
    """GSM-Symbolic has no lm-eval task: its test file is downloaded here and put in the evals volume
    under data/, where gsm_symbolic_cot_number reads it."""
    from huggingface_hub import hf_hub_download

    work = OUT / "_data"
    hf_hub_download("apple/GSM-Symbolic", "main/test.jsonl", repo_type="dataset", local_dir=work / "gsm_symbolic")
    with volume().batch_upload(force=True) as up:
        for f in sorted((work / "gsm_symbolic").rglob("*")):
            if f.is_file() and ".cache" not in f.parts:
                up.put_file(f, f"/data/gsm_symbolic/{f.relative_to(work / 'gsm_symbolic')}")
    log(f"uploaded to {VOLUME}:/data/: gsm_symbolic")
    return 0


# ---- start ----

def parse_model(spec: str) -> tuple[str, str]:
    name, _, src = spec.rpartition("=")
    if src in REFERENCE:
        return name or src, REFERENCE[src]
    expanded = Path(src).expanduser()
    repo, _, rev = src.partition("@")
    is_hub = not src.startswith(("modal:", "/", ".", "~")) and repo.count("/") == 1 and all(repo.split("/"))
    if expanded.is_dir():
        src = str(expanded)
    elif not src.startswith("modal:") and not is_hub:
        raise SystemExit(f"{src}: no such folder (nor a Hugging Face repo id, which has one slash)")
    if not name:
        p = Path(src)
        if p.name == "final_model" and p.is_dir():
            name = p.resolve().parent.name
        elif is_hub:
            name = (repo.split("/")[-1] + (f"@{rev.replace('/', '-')}" if rev else "")).lower()
        else:
            name = src.rstrip("/").split("/")[-1].lower()
    return name, src


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def upload_model(vol, name: str, folder: Path) -> str:
    """A local model folder to models/<name>/ in the evals volume, unless the exact same files are there."""
    have = {}
    try:
        have = {e.path.strip("/"): e.size for e in vol.listdir(f"/models/{name}", recursive=True) if e.type.name == "FILE"}
    except Exception:  # noqa: BLE001  (not there yet)
        pass
    files = sorted(f for f in folder.rglob("*") if f.is_file() and not {"__pycache__", ".cache"} & set(f.parts))
    manifest = {str(f.relative_to(folder)): {"size": f.stat().st_size, "sha256": _sha256(f)} for f in files}
    remote_manifest = None
    manifest_key = f"models/{name}/.upload_manifest.json"
    if manifest_key in have:
        try:
            buf = io.BytesIO()
            vol.read_file_into_fileobj(f"/{manifest_key}", buf)
            remote_manifest = json.loads(buf.getvalue().decode())
        except Exception:  # noqa: BLE001
            remote_manifest = None
    sizes_match = all(have.get(f"models/{name}/{rel}") == meta["size"] for rel, meta in manifest.items())
    if files and remote_manifest == manifest and sizes_match:
        log(f"{name}: already in the evals volume")
    else:
        gb = sum(meta["size"] for meta in manifest.values()) / 1e9
        log(f"{name}: uploading {len(files)} files, {gb:.1f} GB")
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / ".upload_manifest.json"
            mpath.write_text(json.dumps(manifest, sort_keys=True))
            with vol.batch_upload(force=True) as up:
                for f in files:
                    up.put_file(f, f"/models/{name}/{f.relative_to(folder)}")
                up.put_file(mpath, f"/{manifest_key}")
    return f"/vol/models/{name}"


def build_image(app):
    image = (modal.Image.from_registry(BASE_IMAGE).run_commands(*IMAGE_STEPS).run_commands(
        "uv pip freeze --python /opt/venv/bin/python | grep -iE '^(torch|transformers|tokenizers|safetensors|numpy)=='"
        " > /tmp/held2.txt && uv pip install --python /opt/venv/bin/python --no-cache -c /tmp/held2.txt"
        " 'lm-eval[hf,math]==0.4.13' && rm /tmp/held2.txt")
        .add_local_dir(HERE / "sandbox", "/opt/evals", copy=True, ignore=["__pycache__"]))
    with modal.enable_output():
        return image.build(app)


def start(a, sandboxes: dict | None = None) -> int:
    """One sandbox per model. A caller that passes `sandboxes` sees each one as soon as it exists,
    so it can stop them if it is interrupted part way (pretrainbench.benchmarks does)."""
    sandboxes = {} if sandboxes is None else sandboxes
    models = dict(parse_model(m) for m in a.model)
    tasks = a.tasks or SUITES[a.suite]
    unknown = [t for t in tasks if t not in TASKS]
    if unknown:
        raise SystemExit(f"unknown tasks {unknown}; see evals/sandbox/tasks.py")
    tag = a.tag or f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    for name, src in models.items():
        kind = "local folder" if Path(src).is_dir() else "Modal volume" if src.startswith("modal:") else "Hugging Face"
        log(f"{name}: {src} ({kind})")
    log(f"tag {tag}; {len(tasks)} tasks: {', '.join(tasks)}")
    if a.dry_run:
        return 0

    vol = volume()
    have = {e.path.strip("/").split("/")[-1] for e in vol.listdir("/data")} if any(
        e.path.strip("/") == "data" for e in vol.listdir("/")) else set()
    missing = sorted({TASKS[t]["data"] for t in tasks if TASKS[t].get("data") and TASKS[t]["data"] not in have})
    if missing:
        tasks = [t for t in tasks if TASKS[t].get("data") not in missing]
        log(f"skipping the tasks that need {missing}: run `evals/run.py prepare` first")

    app = modal.App.lookup(APP, create_if_missing=True)
    image = build_image(app)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "evals"], capture_output=True, text=True).stdout
    commit += " (evals/ changed locally)" if dirty.strip() else ""
    for name, src in models.items():
        volumes = {"/vol": vol}
        if Path(src).is_dir():
            path = upload_model(vol, name, Path(src))
        elif src.startswith("modal:"):
            vname, _, sub = src.removeprefix("modal:").partition("/")
            if vname == VOLUME:  # the evals volume itself, already at /vol (Modal mounts a volume once)
                path = f"/vol/{sub}"
            else:
                volumes["/src"] = modal.Volume.from_name(vname).read_only()
                path = f"/src/{sub or 'final_model'}"
        else:
            path = src
        out = f"/vol/out/{tag}/{name}"
        script = (f'mkdir -p /vol/out/{tag}; cd /opt/evals; {PY} eval.py "$1" --out "$2.json" --tasks "$3" $4 '
                  f'>> "$2.log" 2>> "$2.err"; echo "EXIT $? after $SECONDS s" >> "$2.log"')
        extra = (([f"--limit={a.limit}"] if a.limit else [])
                 + ([f"--batch-size={a.batch_size}"] if a.batch_size else [])
                 + (["--no-start-token"] if (name in NO_START_TOKEN or getattr(a, "no_start_token", False)) else []))
        sb = modal.Sandbox.create(
            "bash", "-c", script, "_", path, out, ",".join(tasks), " ".join(extra),
            app=app, image=image, **({"cpu": 2, "memory": 8 * 1024} if a.gpu == "none" else
                                     {"gpu": a.gpu, "cpu": 8, "memory": 96 * 1024}),
            timeout=int(a.hours * 3600), volumes=volumes,
            secrets=[modal.Secret.from_dict({"EVAL_SOURCE": f"{name}={src}", "EVAL_COMMIT": commit})])
        sandboxes[name] = sb.object_id
        log(f"{name}: sandbox {sb.object_id}")
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    (OUT / tag / "sandboxes.json").write_text(json.dumps(sandboxes, indent=1))
    log(f"started; follow with: uv run python evals/run.py watch {tag}")
    return 0


# ---- watch ----

def watch(a) -> int:
    ids = json.loads((OUT / a.tag / "sandboxes.json").read_text())
    seen = {k: 0 for k in ids}
    running = set(ids)
    while running:
        for name in sorted(running):
            sb = modal.Sandbox.from_id(ids[name])
            try:
                p = sb.exec("bash", "-c", f"cat /vol/out/{a.tag}/{name}.log 2>/dev/null")
                p.wait()
                lines = p.stdout.read().splitlines()
            except Exception:  # noqa: BLE001  (finished or shutting down)
                lines = []
            for line in lines[seen[name]:]:
                log(f"{name}: {line[:300]}")
            seen[name] = max(seen[name], len(lines))
            if sb.poll() is not None:
                log(f"{name}: sandbox finished (exit {sb.returncode})")
                running.discard(name)
        if running:
            time.sleep(60)
    download(a.tag)
    return 0


def download(tag: str) -> None:
    vol = volume()
    dest = OUT / tag
    for e in vol.listdir(f"/out/{tag}"):
        if e.type.name == "FILE":
            with open(dest / Path(e.path).name, "wb") as f:
                vol.read_file_into_fileobj(e.path, f)
    log(f"results in {dest}; the table: uv run python evals/table.py {dest.relative_to(ROOT)}")
    for res in sorted(dest.glob("*.json")):  # every task's raw outcomes must be there to inspect later
        if res.name == "sandboxes.json":
            continue
        tasks = json.loads(res.read_text()).get("tasks", {})
        lost = [t for t, v in tasks.items() if "error" not in v and not isinstance(v.get("samples"), dict)]
        if lost or not (dest / (res.stem + ".samples.jsonl.gz")).exists():
            log(f"WARNING {res.stem}: no raw per-question samples for {', '.join(lost) or 'any task'}")
    for err in sorted(dest.glob("*.err")):
        text = err.read_text().strip().splitlines()
        if any("Traceback" in line for line in text):
            log(f"{err.name} has a traceback; its last lines:\n  " + "\n  ".join(text[-5:]))


def main() -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download GSM-Symbolic and put it in the evals volume")
    s = sub.add_parser("start", help="one sandbox per model")
    s.add_argument("--model", action="append", required=True, metavar="[NAME=]SOURCE",
                   help=f"repeat for several; reference models: {', '.join(REFERENCE)}")
    s.add_argument("--suite", choices=list(SUITES), default="default", help="default: every task (47); "
                   "generation: the generation tasks only")
    s.add_argument("--tasks", nargs="+", metavar="TASK", help="instead of a suite (names in sandbox/tasks.py)")
    s.add_argument("--limit", type=int, help="questions per task, for a quick check")
    s.add_argument("--tag", help="reuse a tag to finish what its sandboxes didn't")
    s.add_argument("--batch-size", help="lm-eval's batch size (default auto); lower it if a task runs out of GPU memory")
    s.add_argument("--no-start-token", action="store_true", help="do not prepend a BOS/EOS start token")
    s.add_argument("--gpu", default="H100", help="Modal GPU type, or none for a CPU-only plumbing check")
    s.add_argument("--hours", type=float, default=4, help="sandbox timeout (the full suite takes 2-3 h on an H100)")
    s.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    w = sub.add_parser("watch", help="follow the sandboxes' logs, then download the results")
    w.add_argument("tag")
    a = ap.parse_args()
    return {"prepare": prepare, "start": start, "watch": watch}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
