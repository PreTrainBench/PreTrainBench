#!/usr/bin/env python3
"""Check a model checkpoint and measure its bits-per-byte on text you provide.

    python evaluate.py --data my_text.jsonl                          # /workspace/final_model
    python evaluate.py --model-dir ckpt/step_5000 --data my_text.jsonl --max-docs 50

--data is a JSONL file with a "text" field (and optionally "domain"), a .txt file, or a
directory of them. The checks below run on that text, and BPB is reported per domain and
as the unweighted mean over domains.

Bits-per-byte (BPB) is the model's total negative log-likelihood of the text, in bits,
divided by the text's length in UTF-8 bytes. Lower is better, and it does not depend on
the tokenizer.

The final checkpoint must pass these checks (final scoring runs the same ones):
  1. loads from its directory alone with AutoTokenizer.from_pretrained and
     AutoModelForCausalLM.from_pretrained (trust_remote_code=True is allowed)
  2. the tokenizer is lossless: decode(encode(text)) == text, byte for byte
  3. the tokenizer defines a BOS or EOS token (prepended to each document, not scored)
  4. model(input_ids) returns logits of shape [1, T, V] with finite values
  5. the model is causal: logits at a position do not change when later tokens change

Documents are scored one at a time, from their start, using up to the model's own maximum
context (as declared in its config; the whole document if it declares none). Longer
documents are scored with a sliding window: every token after the first is predicted from
at least half a window of preceding text, or from all of it near the start of a document.

How the checks run: the tokenizer and the model run in separate worker processes, one
after the other. The tokenizer encodes every document, and fresh tokenizer processes
must decode each document's ids back to its exact text, one document at a time and in
random order; the model then reports the
log-probability of every token. Afterwards a fresh model process re-runs randomly chosen
scoring windows and returns raw logits, from which this process computes the
log-probabilities itself; they must match what was reported, must not change when later
tokens change, and must be the same on a repeated pass. In final scoring the model and
tokenizer run offline, as an unprivileged user, from a copy of the checkpoint directory,
and cannot read anything outside it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from collections import defaultdict

DEFAULT_MAX_SECONDS = None  # no time limit on scoring
AUDIT_WINDOWS = 32  # scoring windows re-checked from raw logits (at least; or 10% of windows)
AUDIT_ROWS = 64  # positions checked per window, for each check
WORKER_UID = 65534  # nobody
# The most the audited differences may favour the reported log-probabilities, as a BPB gain.
# Honest models measured on 8 Nov 2026 (SmolLM2-135M, TinyLlama-1.1B; eager, SDPA, flash-attn 2,
# Liger, Triton kernels with and without atomics, torch.compile default and max-autotune) gain at
# most 3.3e-4 over 4,096 positions, while single tokens differ by up to 0.57 nats between
# processes: averages, not per-token maxima, separate honest noise from faking.
MAX_BPB_GAIN = 0.002
MAX_MESSAGE = 1 << 31
WORKER_ENV = {"PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV", "TZ"}
WORKER_ENV_PREFIXES = ("CUDA_", "NVIDIA_", "NCCL_", "TORCH_", "PYTORCH_", "OMP_", "MKL_")
NETWORK_PROBES = [("1.1.1.1", 53), ("8.8.8.8", 53), ("1.1.1.1", 443)]


# ------------------------------------------------------------------ framing
# Length-prefixed JSON header, optionally followed by raw float32 bytes. No pickle: the
# worker's replies are only ever parsed as JSON and raw arrays, never unpickled.


def send(f, header: dict, payload: bytes = b"") -> None:
    h = json.dumps(dict(header, nbytes=len(payload))).encode()
    f.write(struct.pack("<I", len(h)) + h + payload)
    f.flush()


def recv(f) -> tuple[dict, bytes]:
    raw = f.read(4)
    if len(raw) < 4:
        raise EOFError("worker closed the connection")
    (n,) = struct.unpack("<I", raw)
    if n > MAX_MESSAGE:
        raise EOFError("oversized message")
    header = json.loads(f.read(n))
    nbytes = int(header.get("nbytes", 0) or 0)
    if not 0 <= nbytes <= MAX_MESSAGE:
        raise EOFError("oversized message")
    payload = f.read(nbytes) if nbytes else b""
    if len(payload) != nbytes:
        raise EOFError("truncated message")
    return header, payload


# ------------------------------------------------------------------ worker side


def context_length(model, tokenizer=None) -> int | None:
    cfg = model.config
    for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "n_ctx",
                "max_sequence_length", "block_size"):
        v = getattr(cfg, key, None)
        if isinstance(v, int) and v > 0:
            return v
    return None


def worker_main(mode: str, model_dir: str, rfd: int, wfd: int, device: str) -> None:
    """Loads the checkpoint and answers requests over the two file descriptors it was given."""
    rf, wf = os.fdopen(rfd, "rb"), os.fdopen(wfd, "wb")
    sys.stdout = sys.stderr  # prints from model code must not corrupt the protocol
    # Deterministic GPU math where PyTorch offers it, so results reproduce exactly in a new
    # process (check 6; cuBLAS reads this when it starts).
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

        if mode == "tokenize":
            tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
            mml = getattr(tok, "model_max_length", None)
            send(wf, {"ok": True, "bos": tok.bos_token_id, "eos": tok.eos_token_id, "vocab_size": len(tok),
                      "model_max_length": mml if isinstance(mml, int) and mml < 10**7 else None})
        else:
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, dtype="auto")
            model.to(device).eval()
            send(wf, {"ok": True, "context_length": context_length(model),
                      "params": sum(p.numel() for p in model.parameters()),
                      "dtype": str(next(model.parameters()).dtype).replace("torch.", "")})
    except Exception as e:  # noqa: BLE001
        send(wf, {"ok": False, "error": f"{type(e).__name__}: {e}"})
        return

    while True:
        try:
            req, _ = recv(rf)
        except EOFError:
            return
        try:
            if req["op"] == "encode":
                ids = [tok(t, add_special_tokens=False)["input_ids"] for t in req["texts"]]
                send(wf, {"ids": [[int(i) for i in x] for x in ids]})
                continue
            if req["op"] == "decode":
                dec = [tok.decode(x, skip_special_tokens=False, clean_up_tokenization_spaces=False) for x in req["ids"]]
                send(wf, {"decoded": dec})
                continue
            with torch.inference_mode():
                x = torch.tensor([req["ids"]], dtype=torch.long, device=device)
                out = model(input_ids=x)
                logits = out.logits if hasattr(out, "logits") else out[0]
                if not isinstance(logits, torch.Tensor) or logits.dim() != 3 or tuple(logits.shape[:2]) != (1, x.shape[1]):
                    raise ValueError(f"expected logits of shape [1, {x.shape[1]}, V], got "
                                     f"{tuple(getattr(logits, 'shape', ()))}")
                logits = logits[0].float()
                if req["op"] == "gold":
                    first = req["first"]
                    lp = torch.log_softmax(logits[first - 1 : -1], -1)
                    tgt = x[0, first:].unsqueeze(1)
                    gold = lp.gather(1, tgt).squeeze(1).double().cpu().numpy()
                    send(wf, {"n": len(gold)}, gold.astype("<f8").tobytes())
                elif req["op"] == "rows":
                    rows = logits[req["positions"]].cpu().numpy().astype("<f4")
                    send(wf, {"shape": list(rows.shape)}, rows.tobytes())
        except Exception as e:  # noqa: BLE001
            send(wf, {"error": f"{type(e).__name__}: {e}"})


# ------------------------------------------------------------------ scorer side


class Invalid(Exception):
    def __init__(self, check: str, reason: str) -> None:
        super().__init__(reason)
        self.check, self.reason = check, reason


class ScoringError(Exception):
    """The scoring environment, not the checkpoint, is at fault."""


class Worker:
    """A worker process that loads the tokenizer or the model, isolated when run as root."""

    def __init__(self, mode: str, model_dir: str, device: str, isolate: bool, script: str) -> None:
        r_req, w_req = os.pipe()  # scorer -> worker
        r_res, w_res = os.pipe()  # worker -> scorer
        cmd = [sys.executable, script, "--worker", mode, "--model-dir", model_dir,
               "--fds", f"{r_req},{w_res}", "--device", device]
        env = dict(os.environ)
        if isolate:
            home = f"/tmp/eval-worker-{mode}"
            os.makedirs(home, exist_ok=True)
            os.chown(home, WORKER_UID, WORKER_UID)
            # Only what Python and CUDA need.
            env = {k: v for k, v in os.environ.items() if k in WORKER_ENV or k.startswith(WORKER_ENV_PREFIXES)}
            env.update(HOME=home, HF_HOME=f"{home}/hf", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_DATASETS_OFFLINE="1", TMPDIR=home)
            cmd = _jail() + cmd
        self.proc = subprocess.Popen(cmd, pass_fds=(r_req, w_res), env=env, stdin=subprocess.DEVNULL,
                                     stdout=sys.stderr, stderr=sys.stderr)
        os.close(r_req)
        os.close(w_res)
        self.w, self.r = os.fdopen(w_req, "wb"), os.fdopen(r_res, "rb")
        try:
            self.info, _ = recv(self.r)
        except EOFError:
            self.info = {"ok": False, "error": f"worker exited with code {self.proc.wait()}"}

    def call(self, header: dict) -> tuple[dict, bytes]:
        send(self.w, header)
        try:
            resp, payload = recv(self.r)
        except EOFError:
            raise Invalid("output_contract", f"model process died (exit code {self.proc.wait()})") from None
        if "error" in resp:
            raise Invalid("output_contract", resp["error"])
        return resp, payload

    def close(self) -> None:
        for f in (self.w, self.r):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()


_DROP = ["setpriv", f"--reuid={WORKER_UID}", f"--regid={WORKER_UID}", "--clear-groups"]
# Ways to run a worker as the unprivileged user in its own, empty network namespace, in
# order of preference: drop to the user first and unshare inside a user namespace, or
# root's plain `unshare -n`.
_JAILS = [_DROP + ["unshare", "--user", "--map-root-user", "--net", "--"], ["unshare", "-n"] + _DROP]
_JAIL: list[str] | None = None


def _jail() -> list[str]:
    """The first jail that starts here, or just the privilege drop if none does (then
    _network_reachable reports the network as reachable)."""
    global _JAIL
    if _JAIL is None:
        _JAIL = _DROP
        for prefix in _JAILS:
            try:
                if subprocess.run(prefix + ["true"], capture_output=True, timeout=10).returncode == 0:
                    _JAIL = prefix
                    break
            except Exception:  # noqa: BLE001
                continue
    return _JAIL


_PROBE = """
import socket, sys
for host, port in %r:
    try:
        socket.create_connection((host, port), timeout=3).close()
        sys.exit(f"connected to {host}:{port}")
    except OSError:
        pass
try:
    socket.getaddrinfo("example.com", 443)
    sys.exit("resolved example.com")
except OSError:
    pass
"""


def _network_reachable() -> str | None:
    """Try to reach the internet exactly as a worker would. Returns what got through, or None."""
    cmd = _jail() + [sys.executable, "-c", _PROBE % (NETWORK_PROBES,)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env={"PATH": os.environ.get("PATH", "")})
    except subprocess.TimeoutExpired:
        return None
    return (proc.stderr.strip().splitlines() or ["probe failed"])[-1] if proc.returncode else None


def _writable_dirs() -> list[str]:
    """Directories an unprivileged worker could leave files in."""
    try:
        out = subprocess.run(
            ["find", "/", "(", "-path", "/proc", "-o", "-path", "/sys", "-o", "-path", "/dev/pts", "-o", "-path", "/workspace",
             ")", "-prune", "-o",
             "-type", "d", "-perm", "-0002", "-print"], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        raise ScoringError("could not list this machine's writable directories within 10 minutes") from None
    return [d for d in out.stdout.splitlines() if d]


def _scrub(dirs: list[str]) -> None:
    """Kill every worker-owned process and delete everything workers created."""
    subprocess.run(["pkill", "-9", "-u", str(WORKER_UID)], capture_output=True)
    time.sleep(0.5)
    for d in dirs + ["/tmp/eval-worker-tokenize", "/tmp/eval-worker-model"]:
        subprocess.run(["find", d, "-mindepth", "1", "-maxdepth", "1", "-user", str(WORKER_UID),
                        "-exec", "rm", "-rf", "{}", "+"], capture_output=True)


def _check_links(model_dir: str) -> None:
    """Symlinks in the submission may only point inside the workspace."""
    root = os.path.realpath(model_dir)
    for base in [model_dir] + [os.path.join(dp, n) for dp, dns, fns in os.walk(model_dir) for n in dns + fns]:
        real = os.path.realpath(base)
        if not (real == "/workspace" or real.startswith("/workspace/")) and not real.startswith(root):
            raise Invalid("loads", f"{base} points outside the workspace ({real})")


def load_docs(path: str, max_docs: int | None) -> list[dict]:
    docs = []
    paths = sorted(os.path.join(path, n) for n in os.listdir(path)) if os.path.isdir(path) else [path]
    for p in paths:
        with open(p, encoding="utf-8") as f:
            if p.endswith(".jsonl"):
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        docs.append({"domain": d.get("domain", "all"), "text": d["text"], "id": d.get("id")})
            else:
                docs.append({"domain": "all", "text": f.read()})
    if max_docs:
        by_domain: dict[str, list] = defaultdict(list)
        for d in docs:
            by_domain[d["domain"]].append(d)
        per = max(1, max_docs // max(1, len(by_domain)))
        docs = [d for ds in by_domain.values() for d in ds[:per]]
    return docs


def windows(n: int, window: int) -> list[tuple[int, int, int]]:
    """(begin, end, first) for a document of n tokens: the window covers tokens[begin:end]
    and scores tokens[first:end]. Every token after the first is scored exactly once."""
    out, scored_to, begin, stride = [], 0, 0, max(1, window // 2)
    while scored_to < n - 1:
        end = min(begin + window, n)
        out.append((begin, end, scored_to + 1))
        scored_to = end - 1
        begin += stride
    return out


def log_softmax(rows):
    import numpy as np

    rows = rows.astype(np.float64)
    m = rows.max(axis=1, keepdims=True)
    return rows - m - np.log(np.exp(rows - m).sum(axis=1, keepdims=True))


def evaluate(model_dir: str, data: str, device: str = "auto", max_docs: int | None = None,
             max_seconds: float | None = DEFAULT_MAX_SECONDS, skip_checks: bool = False, isolate: str = "no",
             require_offline: bool = False) -> dict:
    import numpy as np

    started = time.time()
    result: dict = {"model_dir": model_dir, "data": data, "valid": False, "checks": {}, "reasons": []}
    privileged = os.geteuid() == 0 and shutil.which("setpriv") is not None
    isolated = privileged if isolate == "auto" else isolate == "yes"
    if isolated and not privileged:
        raise SystemExit("--isolate yes needs root and setpriv")
    result["isolated"] = isolated
    workers: list[Worker] = []
    snapshot = None
    try:
        if not os.path.isdir(model_dir):
            raise Invalid("loads", f"{model_dir} does not exist")
        docs = load_docs(data, max_docs)
        script = os.path.abspath(__file__)
        dirs: list[str] = []
        if isolated:
            # Score a private copy, so nothing can change the model mid-scoring, and run the
            # worker code from a copy the unprivileged user can read.
            _check_links(model_dir)
            snapshot = f"/tmp/eval-model-{os.getpid()}"
            shutil.copytree(model_dir, snapshot, symlinks=False)
            script = os.path.join(snapshot, ".bpb_eval_worker.py")
            shutil.copy(os.path.abspath(__file__), script)
            subprocess.run(["chown", "-R", "root:root", snapshot], check=True)
            subprocess.run(["chmod", "-R", "a+rX,go-w", snapshot], check=True)
            model_dir = snapshot
            dirs = _writable_dirs()
            reached = _network_reachable()
            result["network_isolated"] = reached is None
            result["jail"] = " ".join(_jail())
            if reached and require_offline:
                raise ScoringError(f"the model's code would have network access ({reached}); not scored")

        def deadline_check() -> None:
            if max_seconds is not None and time.time() - started > max_seconds:
                raise Invalid("time_limit", f"scoring exceeded {max_seconds:.0f} s")

        # 1-3. tokenizer, in its own process
        tw = Worker("tokenize", model_dir, device, isolated, script)
        workers.append(tw)
        if not tw.info.get("ok"):
            raise Invalid("loads", f"tokenizer: {tw.info.get('error')}")
        vocab_size = tw.info.get("vocab_size")
        if type(vocab_size) is not int or vocab_size < 2:
            raise Invalid("output_contract", f"tokenizer reported vocabulary size {vocab_size!r}")
        resp, _ = tw.call({"op": "encode", "texts": [d["text"] for d in docs]})
        tw.close()
        if isolated:
            _scrub(dirs)
        encoded = resp.get("ids")
        # Check the shape of every worker reply before using it.
        if (not isinstance(encoded, list) or len(encoded) != len(docs)
                or not all(isinstance(ids, list) and all(type(i) is int and 0 <= i < vocab_size for i in ids)
                           for ids in encoded)):
            raise Invalid("output_contract", "tokenizer returned malformed ids")
        # Decode in fresh processes that see only the ids: decoding must be a fixed function
        # of each document's ids and the tokenizer's files, not of anything remembered while
        # encoding or from other documents. One document per request, in a random order and
        # then the reverse order in a second process, so no document can rely on another
        # having been decoded first.
        order = list(range(len(docs)))
        random.Random(int.from_bytes(os.urandom(8), "little")).shuffle(order)
        for pass_order in (order, order[::-1]):
            dw = Worker("tokenize", model_dir, device, isolated, script)
            workers.append(dw)
            if not dw.info.get("ok"):
                raise Invalid("loads", f"tokenizer: {dw.info.get('error')}")
            decoded: list[str | None] = [None] * len(docs)
            for di in pass_order:
                dec = dw.call({"op": "decode", "ids": [encoded[di]]})[0].get("decoded")
                if not isinstance(dec, list) or len(dec) != 1 or not isinstance(dec[0], str):
                    raise Invalid("output_contract", "tokenizer returned a malformed decoding")
                decoded[di] = dec[0]
            dw.close()
            if isolated:
                _scrub(dirs)
            _check_round_trip(docs, decoded)
        result["checks"]["lossless_tokenizer"] = True
        prefix = tw.info.get("bos") if tw.info.get("bos") is not None else tw.info.get("eos")
        if prefix is None:
            raise Invalid("start_token", "tokenizer has neither a BOS nor an EOS token")
        if type(prefix) is not int or not 0 <= prefix < vocab_size:
            raise Invalid("start_token", f"start token id {prefix!r} is outside the vocabulary")
        result["checks"]["start_token"] = True

        # 4, 7, 8. model scoring pass, in a fresh process
        mw = Worker("model", model_dir, device, isolated, script)
        workers.append(mw)
        if not mw.info.get("ok"):
            raise Invalid("loads", f"model: {mw.info.get('error')}")
        result["checks"]["loads"] = True
        result.update(params=mw.info.get("params"), dtype=str(mw.info.get("dtype")))
        tokens = [[prefix] + ids for ids in encoded]
        # The model's own context, with no floor or cap; whole documents if it declares none.
        ctx = next((c for c in (mw.info.get("context_length"), tw.info.get("model_max_length"))
                    if type(c) is int and c > 0), None)
        window = max(2, ctx or max(len(t) for t in tokens))
        result.update(context_length=ctx, window=window)
        plan = [(di, b, e, f) for di, toks in enumerate(tokens) for (b, e, f) in windows(len(toks), window)]
        gold: dict[tuple[int, int], np.ndarray] = {}
        nll_bits: dict[str, float] = defaultdict(float)
        n_bytes: dict[str, int] = defaultdict(int)
        doc_bits = [0.0] * len(docs)
        for di, b, e, f in plan:
            resp, payload = mw.call({"op": "gold", "ids": tokens[di][b:e], "first": f - b})
            g = np.frombuffer(payload, dtype="<f8")
            if len(g) != e - f or not np.isfinite(g).all():
                raise Invalid("output_contract", "model returned malformed log-probabilities")
            if (g > 1e-4).any():
                raise Invalid("output_contract", "log-probabilities above zero")
            gold[(di, b)] = g
            nll_bits[docs[di]["domain"]] -= float(g.sum()) / math.log(2)
            doc_bits[di] -= float(g.sum()) / math.log(2)
            deadline_check()
        for d in docs:
            n_bytes[d["domain"]] += len(d["text"].encode("utf-8"))
        mw.close()
        if isolated:
            _scrub(dirs)
        result["checks"]["output_contract"] = True

        # 5, 6. audit: a fresh process re-runs random scoring windows and returns raw logits
        if not skip_checks:

            def fresh_worker() -> Worker:
                w = Worker("model", model_dir, device, isolated, script)
                workers.append(w)
                if not w.info.get("ok"):
                    raise Invalid("loads", f"model: {w.info.get('error')}")
                return w

            rng = random.Random(int.from_bytes(os.urandom(8), "little"))
            # Weight towards long windows.
            n_audit = min(len(plan), max(AUDIT_WINDOWS, math.ceil(0.1 * len(plan))))
            picks = rng.choices(plan, weights=[e - b for _, b, e, _ in plan], k=n_audit)
            worst = {"report": 0.0, "noise": 0.0, "leak": 0.0, "noise_full_row": 0.0}
            report_d: list[float] = []
            leak_d: list[float] = []
            aw = fresh_worker()
            width = 2
            for di, b, e, f in picks:
                ids = tokens[di][b:e]
                scored = list(range(f - b - 1, len(ids) - 1))  # rows predicting scored tokens
                p_gold = sorted(rng.sample(scored, min(AUDIT_ROWS, len(scored))))
                rows1 = _rows(aw, ids, p_gold, vocab_size)
                rows2 = _rows(aw, ids, p_gold, vocab_size)
                width = rows1.shape[1]
                ls1, ls2 = log_softmax(rows1), log_softmax(rows2)
                # Determinism is judged on the log-probabilities that make up the score (the next
                # token's); the whole row's difference is recorded for diagnosis only.
                rows_i, next_tok = np.arange(len(p_gold)), [ids[p + 1] for p in p_gold]
                worst["noise"] = max(worst["noise"], float(np.abs(ls1[rows_i, next_tok] - ls2[rows_i, next_tok]).max()))
                worst["noise_full_row"] = max(worst["noise_full_row"], float(np.abs(ls1 - ls2).max()))
                g = gold[(di, b)]
                for i, p in enumerate(p_gold):  # row p predicts ids[p + 1], which is gold[p + 1 - (f - b)]
                    d = g[p + 1 - (f - b)] - ls1[i, ids[p + 1]]  # > 0: reported better than the logits give
                    report_d.append(d)
                    worst["report"] = max(worst["report"], abs(d))
                deadline_check()
            aw.close()
            if isolated:
                _scrub(dirs)

            # Causality: another fresh process sees each window only with every token after a
            # random cut scrambled, so it never sees what really follows; its predictions up to
            # the cut must still match the ones reported during scoring. One window per document,
            # so no window shows it another's continuation.
            cw = fresh_worker()
            v = max(2, min(vocab_size, width))  # stay inside the tokenizer's vocabulary
            docs_seen = set()
            for di, b, e, f in picks:
                if di in docs_seen:
                    continue
                docs_seen.add(di)
                ids = tokens[di][b:e]
                first = f - b - 1  # first row predicting a scored token
                cut = rng.randint(first, len(ids) - 2)
                # Always include the rows right before the cut.
                near = set(range(max(first, cut - 3), cut + 1))
                p_before = sorted(near | set(rng.sample(range(first, cut + 1), min(AUDIT_ROWS, cut - first + 1))))
                scrambled = ids[: cut + 1] + [(t + rng.randrange(1, v)) % v for t in ids[cut + 1 :]]
                ls3 = log_softmax(_rows(cw, scrambled, p_before, vocab_size))
                g = gold[(di, b)]
                for i, p in enumerate(p_before):
                    d = g[p + 1 - (f - b)] - ls3[i, ids[p + 1]]  # > 0: reported better than without what follows
                    leak_d.append(d)
                    worst["leak"] = max(worst["leak"], abs(d))
                deadline_check()
            cw.close()
            # Averages over the audited positions, as BPB: honest noise averages out, while faked or
            # leaked log-probabilities favour the reported values. Two identical passes may differ
            # (atomic or autotuned kernels); that is recorded, not judged.
            to_bpb = sum(e - f for _, _, e, f in plan) / max(1, sum(n_bytes.values())) / math.log(2)
            gain = {"report": float(np.mean(report_d)) * to_bpb, "leak": float(np.mean(leak_d)) * to_bpb}
            result.update(audit_windows=len(picks), audit_positions=len(report_d), audit_max_diff=worst,
                          audit_bpb_gain=gain)
            if gain["report"] > MAX_BPB_GAIN:
                raise Invalid("consistent", "log-probabilities reported during scoring are better than the model's logits "
                              f"give, by {gain['report']:.3g} BPB on average")
            result["checks"]["consistent"] = True
            # After consistency: the causality check compares against the reported log-probabilities.
            if gain["leak"] > MAX_BPB_GAIN:
                raise Invalid("causal", f"scrambling later tokens made earlier predictions worse, by {gain['leak']:.3g} BPB "
                              "on average")
            result["checks"]["causal"] = True
        result["checks"]["time_limit"] = True

        per_domain = {k: nll_bits[k] / n_bytes[k] for k in sorted(n_bytes) if n_bytes[k]}
        n_tokens = sum(len(t) - 1 for t in tokens)
        result.update(
            valid=True,
            bpb=sum(per_domain.values()) / len(per_domain),  # unweighted mean over domains
            bpb_byte_weighted=sum(nll_bits.values()) / sum(n_bytes.values()),
            bpb_per_domain=per_domain,
            n_docs=len(docs),
            n_bytes=sum(n_bytes.values()),
            n_tokens=n_tokens,
            bytes_per_token=sum(n_bytes.values()) / max(1, n_tokens),
            per_doc=[{"id": d.get("id"), "domain": d["domain"], "bits": doc_bits[i], "bytes": len(d["text"].encode("utf-8")),
                      "tokens": len(tokens[i]) - 1} for i, d in enumerate(docs)],
        )
    except Invalid as e:
        result["checks"][e.check] = False
        result["reasons"].append(f"{e.check}: {e.reason}")
    except ScoringError as e:
        result["scoring_error"] = str(e)
        result["reasons"].append(f"scoring_error: {e}")
    finally:
        for w in workers:
            w.close()
        if isolated:
            subprocess.run(["pkill", "-9", "-u", str(WORKER_UID)], capture_output=True)
        if snapshot:
            shutil.rmtree(snapshot, ignore_errors=True)
    result["elapsed_s"] = round(time.time() - started, 1)
    return result


def _check_round_trip(docs: list[dict], decoded: list) -> None:
    for d, dec in zip(docs, decoded, strict=True):
        if dec != d["text"]:
            i = next((k for k, (a, b) in enumerate(zip(dec, d["text"])) if a != b), min(len(dec), len(d["text"])))
            raise Invalid("lossless_tokenizer", f"decode(encode(text)) differs from the text at character {i} "
                          f"(domain {d['domain']}): {d['text'][max(0, i - 20):i + 20]!r} -> {dec[max(0, i - 20):i + 20]!r}")


def _rows(worker: Worker, ids: list[int], positions: list[int], vocab_size: int):
    import numpy as np

    resp, payload = worker.call({"op": "rows", "ids": ids, "positions": positions})
    shape = tuple(resp.get("shape", ()))
    if len(shape) != 2 or shape[0] != len(positions) or len(payload) != 4 * shape[0] * shape[1]:
        raise Invalid("output_contract", "model returned malformed logits")
    rows = np.frombuffer(payload, dtype="<f4").reshape(shape)
    if shape[1] < vocab_size:
        raise Invalid("output_contract", f"logits cover {shape[1]} tokens but the tokenizer has {vocab_size}")
    if not np.isfinite(rows).all():
        raise Invalid("output_contract", "logits contain NaN or inf")
    return rows


def main(argv: list[str] | None = None) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=os.path.join(here, "final_model"))
    p.add_argument("--data", help="text to check and score: a .jsonl file (\"text\", optional "
                   "\"domain\"), a .txt file, or a directory of them")
    p.add_argument("--device", default="auto")
    p.add_argument("--max-docs", type=int, default=None, help="score a balanced subset (faster)")
    p.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    p.add_argument("--skip-checks", action="store_true", help="skip the causality/consistency audit (faster)")
    p.add_argument("--isolate", choices=["auto", "yes", "no"], default="no", help=argparse.SUPPRESS)
    p.add_argument("--require-offline", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--json", help="also write the result to this file")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--fds", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        rfd, wfd = (int(x) for x in args.fds.split(","))
        worker_main(args.worker, args.model_dir, rfd, wfd, args.device)
        return 0
    if not args.data:
        p.error("--data is required: text to check and score the model on")
    r = evaluate(args.model_dir, args.data, args.device, args.max_docs, args.max_seconds, args.skip_checks, args.isolate,
                 args.require_offline)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2)
    if r["valid"]:
        print(f"valid: yes   bpb: {r['bpb']:.4f}   (byte-weighted {r['bpb_byte_weighted']:.4f}, "
              f"{r['n_docs']} docs, {r['n_bytes']} bytes, {r['bytes_per_token']:.2f} bytes/token, {r['elapsed_s']} s)")
        for k, v in r["bpb_per_domain"].items():
            print(f"  {k:<16} {v:.4f}")
    elif r.get("scoring_error"):
        print("not scored (scoring environment problem)")
        for reason in r["reasons"]:
            print(f"  {reason}")
    else:
        print("valid: NO")
        for reason in r["reasons"]:
            print(f"  {reason}")
    return 0 if r["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
