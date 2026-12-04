"""Run one model through a list of tasks with lm-eval 0.4.13 and write the results to one JSON file.
run.py runs this in a GPU sandbox; it also runs anywhere lm-eval and torch are installed:

    python evals/sandbox/eval.py MODEL --out results.json --tasks arc_easy_olmes,gsm8k_cot_number [--limit 10]

MODEL is a local folder (a run's final_model) or a Hugging Face repo id. Every sequence starts with
the model's BOS token, or EOS if it has none, as in PreTrainBench's own scorer. Tasks already in the
output file are skipped, so a run that stopped part way can be started again with the same file.
Each question's raw outcome (every choice's log-likelihood, or the full generation) goes to
OUT.samples.jsonl.gz beside it, one line per task; on a rerun of a task the last line counts.
"""
import argparse
import datetime as dt
import gzip
import json
import platform
import os
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")  # MBPP+ and HumanEval+ run the model's code
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
import lm_eval  # noqa: E402
from lm_eval.models.huggingface import HFLM  # noqa: E402

import decode  # noqa: E402
import metrics  # noqa: E402
import olmes  # noqa: E402
from tasks import CUSTOM, TASKS, attach_runs, build  # noqa: E402


class StartTokenLM(HFLM):
    """HFLM with a start token in front of every sequence (lm-eval's rolling windows for perplexity
    tasks already put one there), and greedy decoders for models without generate()."""
    _rolling = False
    _no_start_token = False

    def tok_encode(self, string, add_special_tokens=None, left_truncate_len=None, **kwargs):
        ids = self.tokenizer.encode(string, add_special_tokens=False)
        prepend = add_special_tokens is not False and not self._rolling and not self._no_start_token
        if prepend:
            ids = [self.prefix_token_id] + ids
        if left_truncate_len and len(ids) > left_truncate_len:
            if prepend:
                ids = [self.prefix_token_id] + (ids[-(left_truncate_len - 1):] if left_truncate_len > 1 else [])
            else:
                ids = ids[-left_truncate_len:]
        return ids

    def tok_batch_encode(self, strings, padding_side="left", left_truncate_len=None, truncation=False):
        seqs = [self.tok_encode(s, left_truncate_len=left_truncate_len) for s in strings]
        n = max((len(s) for s in seqs), default=0)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.prefix_token_id
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            if not s:
                continue
            if padding_side == "right":
                ids[i, :len(s)] = torch.tensor(s)
                mask[i, :len(s)] = 1
            elif padding_side == "left":
                ids[i, n - len(s):] = torch.tensor(s)
                mask[i, n - len(s):] = 1
            else:
                raise ValueError(f"unsupported padding_side: {padding_side!r}")
        return ids, mask

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        self._rolling = True
        try:
            return super().loglikelihood_rolling(requests, disable_tqdm)
        finally:
            self._rolling = False

    def _model_generate(self, context, max_length, stop, **kwargs):
        mask = kwargs.get("attention_mask")
        mask = torch.ones_like(context) if mask is None else mask
        max_new = max_length - context.shape[1]

        def stopped(tokens):
            text = self.tokenizer.decode(tokens)
            return any(s in text for s in stop)

        if decode.cached_step(self.model):
            return decode.cached_generate(self.model, context, mask, max_new, stopped, self.eos_id)
        if hasattr(self.model, "generate"):
            return super()._model_generate(context, max_length, stop, **kwargs)
        return decode.greedy_generate(self.model, context, mask, max_new, stopped, self.eos_id)

    @property
    def eos_ids(self):
        out = []
        for src in (getattr(getattr(self.model, "generation_config", None), "eos_token_id", None),
                    getattr(self.model.config, "eos_token_id", None),
                    self.tokenizer.eos_token_id):
            if isinstance(src, int):
                if src not in out:
                    out.append(src)
            elif isinstance(src, (list, tuple)):
                for e in src:
                    if isinstance(e, int) and e not in out:
                        out.append(e)
        return out or [self.prefix_token_id]

    @property
    def eos_id(self):
        return self.eos_ids[0]


def fetch(repo, dest):
    """A Hub model's config, tokenizer and weights (safetensors if it has them), nothing else.
    REPO@BRANCH takes that branch, such as one of a model's intermediate checkpoints."""
    from huggingface_hub import list_repo_files, snapshot_download
    repo, _, revision = repo.partition("@")
    revision = revision or None
    files = list_repo_files(repo, revision=revision)
    weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
    snapshot_download(repo, revision=revision, local_dir=dest, allow_patterns=["*.json", "*.txt", "*.model", "*.tiktoken", "*.py"] + weights,
                      ignore_patterns=["*onnx*", "*flax*", "*tf_*", "*.msgpack", "*.h5", "*.ot", "*/*"])
    return dest


def meta(a, lm, model_dir, config):
    """Where the model came from and how it was run, for reading the results later."""
    import transformers
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    rev = None
    if not Path(a.model).is_dir():
        try:
            from huggingface_hub import model_info
            repo, _, branch = a.model.partition("@")
            rev = model_info(repo, revision=branch or None).sha
        except Exception:  # noqa: BLE001
            pass
    return {"started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source": os.environ.get("EVAL_SOURCE") or a.model, "hub_revision": rev,
            "eval_code_commit": os.environ.get("EVAL_COMMIT"), "modal_task": os.environ.get("MODAL_TASK_ID"),
            "gpu": gpu, "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "lm_eval": lm_eval.__version__,
            "dtype": str(next(lm.model.parameters()).dtype), "params": sum(p.numel() for p in lm.model.parameters()),
            "architecture": type(lm.model).__name__, "vocab_size": len(lm.tokenizer),
            "max_length": a.max_length, "batch_size": a.batch_size, "batch_size_used": getattr(lm, "batch_size", None),
            "decoder": "cached (decode.py)" if decode.cached_step(lm.model) else
                       "model's own generate()" if hasattr(lm.model, "generate") else "slow greedy (decode.py)",
            "tasks_requested": a.tasks.split(","), "limit": a.limit, "config": config}


def dataset_revisions(configs):
    """The Hub commit of each dataset a task read, so its rows and prompts can be rebuilt exactly."""
    from huggingface_hub import dataset_info
    out = {}
    for cfg in (configs or {}).values():
        path = cfg.get("dataset_path") if isinstance(cfg, dict) else None
        if path and "/" in path and path not in out:
            try:
                out[path] = dataset_info(path).sha
            except Exception as e:  # noqa: BLE001
                out[path] = "unknown: " + repr(e)[:100]
    return out


def token_counts(lm, raw, gen, yaml_limit=None):
    """Adds each generation's prompt and output length in this model's tokens to its record, and
    whether the prompt was cut on the left or the output reached the limit. Returns the totals."""
    cut = hit = n = 0
    for recs in raw.values():
        for r in recs:
            prompt = r.pop("_prompt", None)
            if "output" not in r or not isinstance(prompt, str):
                continue
            limit = (gen or {}).get("max_gen_toks") or yaml_limit or lm.max_gen_toks
            r["prompt_tokens"] = len(lm.tok_encode(prompt))
            r["output_tokens"] = len(lm.tok_encode(r["output"], add_special_tokens=False))
            r["prompt_cut"] = r["prompt_tokens"] > lm.max_length - limit
            r["hit_limit"] = r["output_tokens"] >= limit
            cut, hit, n = cut + r["prompt_cut"], hit + r["hit_limit"], n + 1
    return {"generations": n, "prompt_cut": cut, "hit_limit": hit} if n else {}


def check_decoder(lm, out):
    """Batched decoding, left padding included, must pick the same tokens as the model's own forward
    pass on each prompt alone. The prompts differ in length, so all but the longest are padded."""
    prompts = ["The capital of France is", "def add(a, b):\n    return a + b\n\nprint(add(2,",
               "Question: Tom has 3 apples and buys 5 more. How many apples does he have?\nAnswer:"]
    ids, mask = lm.tok_batch_encode(prompts)
    ids, mask = ids.to(lm.device), mask.to(lm.device)
    fast = lm._model_generate(ids, ids.shape[1] + 16, [], attention_mask=mask)
    agree = total = after = 0
    eos_set = set(lm.eos_ids)
    filler = eos_set | {lm.tokenizer.pad_token_id, lm.prefix_token_id}
    for p, f in zip(prompts, fast[:, ids.shape[1]:].tolist()):
        seq = lm.tok_encode(p)
        for k, want in enumerate(f):
            with torch.no_grad():
                got = lm.model(torch.tensor([seq], device=lm.device)).logits[0, -1].argmax().item()
            agree += got == want
            total += 1
            seq.append(want)
            if want in eos_set:  # the rest of the row must be EOS or padding: text written after the end
                after += sum(t not in filler for t in f[k + 1:])  # would be scored as part of the answer
                break
    print(f"batched decoding agrees with the model's forward on {agree}/{total} tokens; "
          f"{after} tokens written after the end token", flush=True)
    out["decode_check"] = f"{agree}/{total}"
    out["decode_check_after_eos"] = after
    if after:
        raise SystemExit("the decoder keeps writing after the end token")
    if agree < 0.9 * total:
        raise SystemExit("batched decoding disagrees with the model's forward")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="local folder or Hugging Face repo id")
    ap.add_argument("--out", required=True, help="results JSON (read first: tasks in it are skipped)")
    ap.add_argument("--tasks", required=True, help="comma-separated names from tasks.py")
    ap.add_argument("--limit", type=int, help="questions per task, for a quick check")
    ap.add_argument("--data", default="/vol/data", help="folder with what run.py prepare made")
    ap.add_argument("--max-length", type=int, default=2048, help="context length for lm-eval")
    ap.add_argument("--batch-size", default="auto")
    ap.add_argument("--cache", default="/tmp/models", help="where Hub models are downloaded to")
    ap.add_argument("--no-start-token", action="store_true",
                    help="do not prepend a BOS/EOS start token (for models trained without one, e.g. Olmicro)")
    a = ap.parse_args()

    t0 = time.time()
    model_dir = a.model if Path(a.model).is_dir() else fetch(a.model, f"{a.cache}/{a.model.replace('/', '--')}")
    config = json.loads((Path(model_dir) / "config.json").read_text())
    cuda = torch.cuda.is_available()
    lm = StartTokenLM(pretrained=model_dir, trust_remote_code="auto_map" in config,  # a run's own model code
                      dtype="bfloat16" if cuda else "float32", device="cuda" if cuda else "cpu",
                      batch_size=a.batch_size, max_batch_size=64, max_length=a.max_length)
    lm._no_start_token = a.no_start_token
    gc = getattr(lm.model, "generation_config", None)
    if gc is not None and getattr(gc, "max_new_tokens", None):  # e.g. Qwen's 2048 overrides lm-eval's limit
        print("dropping the model's own max_new_tokens =", gc.max_new_tokens, flush=True)
        gc.max_new_tokens = None
    start_id = None if a.no_start_token else lm.prefix_token_id
    print("model", a.model, type(lm.model).__name__,
          "no start token" if a.no_start_token else f"start token {start_id} {lm.tokenizer.decode([start_id])!r}",
          flush=True)

    out = {"model": a.model, "start_token_id": start_id, "lm_eval": lm_eval.__version__, "tasks": {}}
    if os.path.exists(a.out):
        out = json.load(open(a.out))
    out.setdefault("meta", []).append(meta(a, lm, model_dir, config))  # one entry per sandbox that wrote here
    stamp = {k: out["meta"][-1][k] for k in ("started", "eval_code_commit", "decoder", "dtype", "batch_size",
                                             "max_length", "modal_task")}  # on each task: which run made it
    samples_path = a.out.removesuffix(".json") + ".samples.jsonl.gz"
    if decode.cached_step(lm.model) or hasattr(lm.model, "generate"):
        check_decoder(lm, out)
    else:
        print("no generate(): generation tasks use the slow one-row-at-a-time decoder", flush=True)

    for task in a.tasks.split(","):
        if task in out["tasks"] and "error" not in out["tasks"][task]:
            print(task, "already done", flush=True)
            continue
        shots = TASKS[task]["shots"]
        t = time.time()
        try:
            gen = TASKS[task].get("gen")  # this task's own token limit or stop strings, over lm-eval's
            if task in CUSTOM:  # scored by olmes.py, not by lm-eval's tasks
                res = olmes.run(lm, task, a.limit)
            else:
                built = build(task, a.data)
                res = lm_eval.simple_evaluate(model=lm, tasks=built, num_fewshot=shots, limit=a.limit,
                                              log_samples=True, bootstrap_iters=1000, confirm_run_unsafe_code=True,
                                              gen_kwargs=dict(gen) if gen else None)
                if task not in res["results"] and built[0] in res["results"]:  # an lm-eval group run under our name
                    res["results"][task] = res["results"].pop(built[0])
                for key, fn in (("continuous", metrics.continuous), ("examples", metrics.examples),
                                ("per_question", lambda s: metrics.per_question(s, TASKS[task]["metric"]))):
                    try:
                        res[key] = fn(res["samples"])
                    except Exception:  # never lose a task's scores over the extras
                        res[key] = "failed: " + traceback.format_exc()[-300:]
            try:
                raw = res.pop("raw", None)
                if raw is None:
                    raw = metrics.raw(res["samples"], TASKS[task]["metric"])
                attach_runs(raw)  # what each generated program did when run, for the tasks scored by tasks.py
                limits = {(c.get("generation_kwargs") or {}).get("max_gen_toks") for c in res.get("configs", {}).values()
                          if isinstance(c, dict)} - {None}
                room = token_counts(lm, raw, gen, max(limits) if limits else None)
                with gzip.open(samples_path, "at") as f:
                    f.write(json.dumps({"task": task, "limit": a.limit, "prompt_room": room, "raw": raw},
                                       default=str) + "\n")
                saved = {"questions": sum(len(v) for v in raw.values()), **room}
            except Exception:  # never lose a task's scores over the extras
                saved = "failed: " + traceback.format_exc()[-300:]
                print(task, "raw samples not saved:", saved, flush=True)
            extra = {k: res[k] for k in ("continuous", "examples", "per_question") if k in res}
            # the task as lm-eval resolved it: prompt template, stop strings, limits, filters and their regexes
            extra["config"] = {k: res[k] for k in ("configs", "versions", "n-shot") if k in res}
            extra["config"]["dataset_revisions"] = dataset_revisions(
                # BasicSkills has no "data" entry in SPECS: its files are read straight from its Hub repo
                res.get("configs") or {task: {"dataset_path": olmes.SPECS.get(task.removesuffix("_olmes"), {}).get(
                    "data", ("allenai/basic-skills",) if task == "basic_skills_olmes" else ("",))[0]}})
            out["tasks"][task] = {"shots": shots, "limit": a.limit, "results": res["results"], **extra,
                                  "samples": saved, "run": {**stamp, "batch_size_used": getattr(lm, "batch_size", None)},
                                  "seconds": round(time.time() - t)}
            print(task, metrics.headline(task, res), str(extra.get("continuous", ""))[:200], f"{time.time() - t:.0f}s", flush=True)
        except Exception:
            out["tasks"][task] = {"shots": shots, "error": traceback.format_exc()[-3000:]}
            print(task, "FAILED", traceback.format_exc()[-1200:].replace("\n", " | "), flush=True)
        with open(a.out, "w") as f:
            json.dump(out, f, default=str)
    out["seconds"] = out.get("seconds", 0) + round(time.time() - t0)
    with open(a.out, "w") as f:
        json.dump(out, f, default=str)
    print("done in", out["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
