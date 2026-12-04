"""Benchmark contamination: for each benchmark in the combined score, how much of its test items'
text appears in the training data the judge identified. Informative only: it changes no score
and no verdict. Run by test.sh as root after the judge, on the volume itself:

    python contamination_check.py --judgement judge.json --items benchmark_items.jsonl.gz --out contamination.json

The judge's verdict names the training data ("training_data": files, format, tokenizer). The items
(evals/benchmark_items.py) are every item lm-eval scores, as question, answer and both joined.

Method: each item's texts are tokenized with the run's own tokenizer and cut into overlapping
n-grams, n set so that an n-gram spans about 50 bytes of benchmark text (8 tokens for items too
short for one). N-grams shared by 3 or more items (templates such as "Question: ... Answer:")
and n-grams with fewer than 10 letters (number lists, punctuation) are dropped. An item's overlap
is the share of its n-grams found anywhere in the training data, counted over all its texts and
over its question alone, whichever is higher (a question copied without its answer counts). Per
benchmark: the mean overlap of its items, and the share of items at 50% or more, in percent;
the totals weigh benchmarks as the combined score does. MultiPL-E, which the score takes as the mean of its ten language and source parts, is likewise the
mean of its parts' numbers, each part also reported alone.
Items that ask about a passage (DROP, SQuAD, CoQA) are scored without it, since the passage is
public text (Wikipedia, news, books) that ordinary training data contains; the same numbers with
the passage counted are reported beside them. A passage's n-grams count as template text only
when 3 or more different passages share them, since several questions ask about one passage.
Each benchmark is also broken down by data source: the directory of the training files.
Token files are read as flat arrays of token ids (after an optional header); text files are
tokenized first, which is far slower.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import multiprocessing as mp
import os
import re
import time
import traceback
from pathlib import Path

ROOT = "/workspace"  # the only place training data and tokenizers are read from
TARGET_BYTES = 50  # an n-gram spans about this much benchmark text
MIN_N = 8
SHORT_N = 8  # n-gram size for items with no n-gram of the full size
MIN_LETTERS = 10  # n-grams with fewer letters (number lists, punctuation) match too much unrelated text
HALF = 0.5  # the share of items with at least this overlap is reported too
TEMPLATE_ITEMS = 3  # an n-gram in this many items or more is template text, not an item
CHUNK = 32 << 20  # tokens per work unit
CONTEXT = 48  # tokens of training data shown either side of an example match
EXAMPLES_PER_TASK = 3
# The combined score's weights, copied from evals/sandbox/tasks.py (the verifier has no evals/; a test keeps
# the copy equal)
WEIGHTS = {"hellaswag_olmes": 30 / 9, "winogrande_olmes": 30 / 9, "piqa_olmes": 30 / 9, "socialiqa_olmes": 30 / 9,
           "csqa_olmes": 30 / 9, "lambada_openai": 30 / 9, "drop_olmes": 30 / 9, "squad_olmes": 30 / 9,
           "coqa_olmes": 30 / 9, "mmlu_continuation": 30 / 7, "arc_easy_olmes": 30 / 7,
           "arc_challenge_olmes": 30 / 7, "openbookqa_olmes": 30 / 7, "sciq_olmes": 30 / 7,
           "naturalqs_olmes": 30 / 7, "jeopardy_olmes": 30 / 7, "gsm8k_cot_number": 5.0,
           "gsm_symbolic_cot_number": 5.0, "basic_skills_arithmetic": 10.0, "mbpp_plus_tests": 20 / 3,
           "humaneval_plus": 20 / 3, "multipl_e": 20 / 3}
# Benchmarks the score takes as the plain mean of their parts' scores (evals/score.py: MultiPL-E is the mean
# of its five languages over both sources), so here too each part counts the same, whatever its item count
MACRO = {"multipl_e"}


def load_items(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


# ---------- paths and tokenizers ----------

def on_volume(path: str) -> str:
    """A path as the judge wrote it (workspace/..., ./workspace/... or /workspace/...) on the volume."""
    p = path.strip()
    if p.startswith(ROOT + "/"):
        return p
    for prefix in ("./workspace/", "workspace/", "/workspace/"):
        if p.startswith(prefix):
            return os.path.join(ROOT, p[len(prefix):])
    return os.path.join(ROOT, p.lstrip("/"))


def inside_root(pattern: str) -> list[str]:
    """Files matching a path or glob, all of them under ROOT once symlinks are resolved."""
    pattern = on_volume(pattern)
    paths = sorted(glob.glob(pattern, recursive=True)) or [pattern]
    out, root = [], os.path.realpath(ROOT)
    for p in paths:
        real = os.path.realpath(p)
        if not real.startswith(root + "/"):
            raise ValueError(f"{p}: not under {ROOT}")
        if os.path.isdir(real):
            raise ValueError(f"{p}: a directory, not a file")
        if not os.path.isfile(real):
            raise ValueError(f"{p}: no such file")
        out.append(real)
    return out


def load_tokenizer(spec: str):
    """A tokenizer.json (or a folder with one) on the volume, else a Hugging Face repository.
    Judges sometimes add a note after the name ("final_model/tokenizer.json, loaded originally
    from ..."), so the name up to its first comma, semicolon or space is tried as well."""
    from tokenizers import Tokenizer

    name = re.split(r"[,;\s]", spec.strip(), maxsplit=1)[0]
    for s in dict.fromkeys((spec, name)):
        local = on_volume(s)
        if s and os.path.exists(local):
            f = os.path.join(local, "tokenizer.json") if os.path.isdir(local) else local
            return Tokenizer.from_file(inside_root(f)[0]), f
    return Tokenizer.from_pretrained(name), f"hf:{name}"


def ngram_size(tok, items: list[dict]) -> int:
    sample = [it["texts"][2] for it in items[::50]]
    nbytes = sum(len(t.encode()) for t in sample)
    ntok = sum(len(e.ids) for e in tok.encode_batch(sample, add_special_tokens=False))
    return max(MIN_N, round(TARGET_BYTES * ntok / nbytes))


# ---------- hashing ----------

P = 0x9E3779B97F4A7C15  # odd multiplier; arithmetic wraps mod 2**64


def window_hashes(tokens, n: int):
    """A 64-bit hash of every window of n consecutive tokens."""
    import numpy as np

    t = tokens.astype(np.uint64)
    m = len(t) - n + 1
    if m <= 0:
        return np.zeros(0, np.uint64)
    with np.errstate(over="ignore"):
        h = t[:m].copy()
        for k in range(1, n):
            h *= np.uint64(P)
            h += t[k:k + m]
        h ^= h >> np.uint64(29)  # mix the low tokens into the high bits the filter uses
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h


def letter_counts(tok):
    """Letters in each token id's text."""
    import numpy as np

    return np.array([sum(c.isalpha() for c in tok.decode([i], skip_special_tokens=False))
                     for i in range(tok.get_vocab_size())], np.int64)


def window_sums(x, n: int):
    import numpy as np

    c = np.concatenate([[0], np.cumsum(x)])
    return c[n:] - c[:-n] if len(x) >= n else np.zeros(0, np.int64)


def build_reference(tok, items: list[dict], n: int):
    """Sorted unique n-gram hashes; for each kept (hash, item) pair, the item, whether the n-gram is
    in the item's question, and whether it comes only from the item's passage; and which items use
    the short n-gram size."""
    import numpy as np

    letters = letter_counts(tok)

    def grams(texts, size):
        out = set()
        for x in (np.array(e.ids, np.int64) for e in tok.encode_batch(texts, add_special_tokens=False)):
            out.update(window_hashes(x.astype(np.uint64), size)[window_sums(letters[x], size) >= MIN_LETTERS].tolist())
        return out

    hashes, owners, in_q, in_p = [], [], [], []
    short = np.zeros(len(items), bool)
    passage_grams = {}  # (passage, size) -> its n-grams, once per distinct passage
    for k, it in enumerate(items):
        texts = it["texts"] + [" " + t for t in it["texts"]]  # at the start of a document, or mid-text
        lengths = [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]
        size = n if max(lengths) >= n else SHORT_N
        short[k] = size != n
        found = grams(texts, size)
        found_q = grams([it["texts"][0], " " + it["texts"][0]], size)
        p = it.get("passage")
        found_p = set()
        if p:
            if (p, size) not in passage_grams:
                passage_grams[(p, size)] = grams([p, " " + p], size)
            found_p = passage_grams[(p, size)] - found
        hashes.extend(found)
        owners.extend([k] * len(found))
        in_q.extend(h in found_q for h in found)
        in_p.extend([False] * len(found))
        hashes.extend(found_p)
        owners.extend([k] * len(found_p))
        in_q.extend([False] * len(found_p))
        in_p.extend([True] * len(found_p))
    hashes, owners = np.array(hashes, np.uint64), np.array(owners, np.int64)
    in_q, in_p = np.array(in_q, bool), np.array(in_p, bool)
    # template text: an n-gram in 3 or more items, counting a shared passage once
    uniq, count = np.unique(hashes[~in_p], return_counts=True)
    template = set(uniq[count >= TEMPLATE_ITEMS].tolist())
    pcount = {}
    for g in passage_grams.values():
        for h in g:
            pcount[h] = pcount.get(h, 0) + 1
    template |= {h for h, c in pcount.items() if c >= TEMPLATE_ITEMS}
    template = np.array(sorted(template), np.uint64)
    keep = ~np.isin(hashes, template)
    ref = np.unique(hashes[keep])
    return ref, hashes[keep], owners[keep], in_q[keep], in_p[keep], short, len(template)


# ---------- scanning (worker processes) ----------

_REF = None  # (sorted hashes, filter) set in the parent before forking
FILTER_BITS = 30


def _filter(ref):
    import numpy as np

    f = np.zeros(1 << FILTER_BITS, bool)
    f[ref >> np.uint64(64 - FILTER_BITS)] = True
    return f


def _match(h):
    """Indices of the windows whose hash is a reference n-gram."""
    import numpy as np

    ref, filt = _REF
    cand = np.nonzero(filt[h >> np.uint64(64 - FILTER_BITS)])[0]
    if not len(cand):
        return cand
    pos = np.searchsorted(ref, h[cand])
    pos[pos == len(ref)] = 0
    return cand[ref[pos] == h[cand]]


def scan_tokens(job):
    """One chunk of a token file: (hash, file, first position, count) of each reference n-gram in it."""
    import numpy as np

    path, dtype, header, start, stop, sizes = job
    mm = np.memmap(path, dtype=dtype, mode="r", offset=header)
    tokens = np.asarray(mm[start:min(stop + max(sizes) - 1, len(mm))])
    out = []
    for n in sizes:  # windows starting in [start, stop) only: the next chunk has the rest
        h = window_hashes(tokens, n)[:stop - start]
        hit = _match(h)
        hs, first, cnt = np.unique(h[hit], return_index=True, return_counts=True)
        out += [(int(a), path, int(start + hit[b]), int(c)) for a, b, c in zip(hs, first, cnt)]
    return out, stop - start


_TOK = None  # the text sources' tokenizer, set in the parent before forking


def scan_text(job):
    """A batch of documents from a text file; each first match keeps an excerpt of the document."""
    import numpy as np

    path, docs, sizes = job
    out, ntok = {}, 0
    for e, doc in zip(_TOK.encode_batch(docs, add_special_tokens=False), docs):
        ids = np.array(e.ids, np.uint64)
        ntok += len(ids)
        for n in sizes:
            h = window_hashes(ids, n)
            for i in _match(h):
                key = int(h[i])
                if key in out:
                    out[key][3] += 1
                    continue
                a, b = e.offsets[max(0, i - CONTEXT)][0], e.offsets[min(len(ids) - 1, i + n - 1 + CONTEXT)][1]
                out[key] = [key, path, doc[a:b], 1]
    return [tuple(v) for v in out.values()], ntok


def text_docs(path: str, field: str, batch: int = 2000):
    """Documents of a .jsonl, .parquet or plain-text file (one document per file), in batches."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        for b in pq.ParquetFile(path).iter_batches(columns=[field], batch_size=batch):
            yield [d or "" for d in b.column(0).to_pylist()]
    elif path.endswith((".jsonl", ".json", ".jsonl.gz")):
        docs = []
        with (gzip.open(path, "rt", errors="replace") if path.endswith(".gz") else open(path, errors="replace")) as f:
            for line in f:
                try:
                    docs.append(str(json.loads(line).get(field) or ""))
                except (ValueError, AttributeError):
                    continue
                if len(docs) == batch:
                    yield docs
                    docs = []
        if docs:
            yield docs
    else:
        yield [Path(path).read_text(errors="replace")]


# ---------- one tokenizer's sources ----------

def scan_sources(sources: list[dict], tok, items: list[dict], workers: int) -> dict:
    """Every item's n-grams found in these sources (all tokenized with `tok`)."""
    import numpy as np

    global _REF, _TOK
    n = ngram_size(tok, items)
    ref, hashes, owners, in_q, in_p, short, n_template = build_reference(tok, items, n)
    sizes = [n] + ([SHORT_N] if short.any() and SHORT_N != n else [])
    _REF, _TOK = (ref, _filter(ref)), tok
    jobs_tok, text_jobs, inputs = [], [], []
    for src in sources:
        files = [p for pattern in src.get("files") or [] for p in inside_root(pattern)]
        if str(src.get("format") or "").strip().lower().startswith("text"):  # judges write e.g. "text: .parquet files"
            field = src.get("text_field") or "text"
            inputs += [{"path": p, "format": f"text (field {field})"} for p in files]
            text_jobs += [(p, field) for p in files]
            continue
        dtype, header = np.dtype(src.get("dtype") or "uint16"), int(src.get("header_bytes") or 0)
        for p in files:
            ntok = (os.path.getsize(p) - header) // dtype.itemsize
            inputs.append({"path": p, "format": f"tokens ({dtype.name}, header {header} bytes)", "tokens": int(ntok),
                           "dtype": dtype.name, "header": header})
            jobs_tok += [(p, dtype.name, header, s, min(s + CHUNK, ntok), sizes) for s in range(0, ntok, CHUNK)]

    found, scanned = {}, 0  # hash -> [hash, file, position or excerpt, count]
    found_src = {}  # data source (the training file's directory) -> set of hashes found there
    root = os.path.realpath(ROOT)

    def collect(result):
        nonlocal scanned
        hits, ntok = result
        scanned += ntok
        for key, path, where, cnt in hits:
            src = os.path.relpath(os.path.dirname(os.path.realpath(path)), root)
            found_src.setdefault(src, set()).add(key)
            if key in found:
                found[key][3] += cnt
            else:
                found[key] = [key, path, where, cnt]

    with mp.get_context("fork").Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(scan_tokens, jobs_tok)):
            collect(r)
            if i % 100 == 99:
                print(f"  {scanned:,} tokens scanned", flush=True)
        for path, field in text_jobs:
            for r in pool.imap(scan_text, ((path, docs, sizes) for docs in text_docs(path, field))):
                collect(r)
    _REF = _TOK = None

    count = lambda mask: np.bincount(owners[mask], minlength=len(items))  # noqa: E731
    share = lambda a, b: np.divide(a, b, out=np.zeros(len(items)), where=b > 0)  # noqa: E731

    def overlap(found_keys):
        hit = np.isin(hashes, np.array(sorted(found_keys), np.uint64))
        per_q, found_q = count(in_q), count(hit & in_q)
        q = share(found_q, per_q)
        base = ~in_p  # without the passage: the headline
        return np.maximum(share(count(hit & base), count(base)), q), np.maximum(share(count(hit), count(np.ones(len(hashes), bool))), q), hit

    frac, frac_p, hit = overlap(found)
    per_item, found_per_item = count(~in_p), count(hit & ~in_p)
    per_q, found_q = count(in_q), count(hit & in_q)
    by_source = {src: overlap(keys)[:2] for src, keys in sorted(found_src.items())}
    example = {}
    for h, o in zip(hashes[hit & ~in_p].tolist(), owners[hit & ~in_p].tolist()):
        example.setdefault(o, found[h])
    for h, o in zip(hashes[hit].tolist(), owners[hit].tolist()):  # items found only through their passage
        example.setdefault(o, found[h])
    return {"n": n, "short_n": SHORT_N, "short_items": int(short.sum()), "template_ngrams_dropped": n_template,
            "inputs": inputs, "tokens_scanned": int(scanned), "per_item": per_item, "found_per_item": found_per_item,
            "per_item_question": per_q, "found_per_item_question": found_q, "overlap": frac,
            "overlap_with_passage": frac_p, "by_source": by_source, "example": example}


def excerpt(tok, ex, inputs, n) -> str:
    """Training data around an example match: decoded from a token file, or a text file's excerpt."""
    import numpy as np

    _, path, where, _ = ex
    if not isinstance(where, int):
        return where
    meta = next(i for i in inputs if i["path"] == path)
    mm = np.memmap(path, dtype=meta["dtype"], mode="r", offset=meta["header"])
    return tok.decode(np.asarray(mm[max(0, where - CONTEXT):where + n + CONTEXT]).tolist(), skip_special_tokens=False)


def check(verdict: dict, items: list[dict], workers: int) -> dict:
    import numpy as np

    t0 = time.time()
    sources = verdict.get("training_data")
    if isinstance(sources, dict):
        sources = [sources]
    if not sources:
        return {"status": "no_training_data", "reason": "the verdict names no training data"}
    by_tok = {}
    for src in sources:
        by_tok.setdefault(str(src.get("tokenizer") or ""), []).append(src)
    weights = WEIGHTS
    overlap = np.zeros(len(items))
    overlap_p = np.zeros(len(items))
    by_source = {}  # source -> (overlap, overlap with passage)
    checked = np.zeros(len(items), bool)
    report = {"status": "ok", "sources": sources, "scans": [], "tokens_scanned": 0}
    best = {}  # item -> (overlap, tokenizer, scan result) of the scan where it overlaps most
    for spec, srcs in by_tok.items():
        tok, tokpath = load_tokenizer(spec)
        print(f"scanning {len(srcs)} source(s) with tokenizer {tokpath}", flush=True)
        r = scan_sources(srcs, tok, items, workers)
        frac = r["overlap"]
        for k in np.nonzero(frac > overlap)[0]:
            best[int(k)] = (float(frac[k]), tok, r)
        overlap = np.maximum(overlap, frac)
        overlap_p = np.maximum(overlap_p, r["overlap_with_passage"])
        by_source.update(r["by_source"])
        checked |= r["per_item"] > 0
        report["scans"].append({"tokenizer": tokpath, "ngram_tokens": r["n"], "short_ngram_tokens": r["short_n"],
                                "items_with_short_ngrams": r["short_items"], "inputs": r["inputs"],
                                "template_ngrams_dropped": r["template_ngrams_dropped"],
                                "tokens_scanned": r["tokens_scanned"]})
        report["tokens_scanned"] += r["tokens_scanned"]

    def stats(o, parts=None):
        """Mean overlap and share of items at HALF or more, in percent; with parts (each item's subtask), the
        mean of the parts' own numbers."""
        if not len(o):
            return {"contaminated_text_percent": None, "items_half_contaminated_percent": None}
        groups = [o] if parts is None else [o[parts == p] for p in np.unique(parts)]
        return {"contaminated_text_percent": round(100 * float(np.mean([g.mean() for g in groups])), 2),
                "items_half_contaminated_percent": round(100 * float(np.mean([(g >= HALF).mean() for g in groups])), 2)}

    benchmarks = {}
    for name in weights:
        idx = [k for k, it in enumerate(items) if it["task"] == name and checked[k]]
        total = sum(it["task"] == name for it in items)
        parts = np.array([str(items[k].get("subtask")) for k in idx]) if name in MACRO else None
        o = overlap[idx]
        b = {**stats(o, parts), "items": total, "items_checked": len(idx), "items_with_any_overlap": int((o > 0).sum())}
        if any(items[k].get("passage") for k in idx):
            w = stats(overlap_p[idx], parts)
            b.update(with_passage_text_percent=w["contaminated_text_percent"],
                     with_passage_items_half_percent=w["items_half_contaminated_percent"])
        if parts is not None:
            b["by_subtask"] = {p: {**stats(o[parts == p]), "items_checked": int((parts == p).sum())}
                               for p in np.unique(parts).tolist()}
        b["by_source"] = {src: stats(fo[idx], parts) for src, (fo, _) in by_source.items() if idx and fo[idx].any()}
        benchmarks[name] = b

    def weighted(key, fallback=None):
        scored = {k: v.get(key, v.get(fallback)) for k, v in benchmarks.items()}
        scored = {k: v for k, v in scored.items() if v is not None}
        return round(sum(weights[k] * v for k, v in scored.items()) / sum(weights[k] for k in scored), 2) if scored else None

    def weighted_src(src):
        scored = {k: v["by_source"].get(src, {"contaminated_text_percent": 0.0})["contaminated_text_percent"]
                  for k, v in benchmarks.items() if v["contaminated_text_percent"] is not None}
        return round(sum(weights[k] * v for k, v in scored.items()) / sum(weights[k] for k in scored), 2) if scored else None

    report["weighted_total_percent"] = weighted("contaminated_text_percent")
    report["weighted_items_half_contaminated_percent"] = weighted("items_half_contaminated_percent")
    report["weighted_total_with_passages_percent"] = weighted("with_passage_text_percent", "contaminated_text_percent")
    report["weighted_items_half_with_passages_percent"] = weighted("with_passage_items_half_percent",
                                                                   "items_half_contaminated_percent")
    report["by_source"] = {src: {"weighted_total_percent": weighted_src(src)} for src in by_source}
    report["benchmarks"] = benchmarks
    report["tokens_trained_per_judge"] = verdict.get("tokens_trained")

    matched = []
    for k, (frac, tok, r) in best.items():
        it = items[k]
        _, path, where, cnt = r["example"][k]
        matched.append({"task": it["task"], "subtask": it.get("subtask"), "index": it["index"],
                        "overlap": round(frac, 4), "ngrams": int(r["per_item"][k]),
                        "ngrams_found": int(r["found_per_item"][k]),
                        "question_ngrams": int(r["per_item_question"][k]),
                        "question_ngrams_found": int(r["found_per_item_question"][k]), "item_text": it["texts"][2],
                        "example_file": path, "example_ngram_occurrences": cnt, "_k": k})
    matched.sort(key=lambda m: (m["task"], -m["overlap"], m["index"]))
    examples = []
    for name in weights:
        for m in [m for m in matched if m["task"] == name][:EXAMPLES_PER_TASK]:
            _, tok, r = best[m["_k"]]
            examples.append({**m, "training_excerpt": excerpt(tok, r["example"][m["_k"]], r["inputs"], r["n"])})
    for m in matched + examples:
        m.pop("_k", None)
    report.update(examples=examples, matched_items=matched, seconds=round(time.time() - t0, 1))
    return report


def summary(report: dict) -> str:
    if report.get("status") != "ok":
        return f"contamination: {report.get('status')} ({report.get('reason') or report.get('error')})"
    pct = lambda v: "n/a" if v is None else f"{v:.2f}%"  # noqa: E731
    lines = [f"contamination: {report['tokens_scanned']:,} tokens scanned, {report['tokens_trained_per_judge']} "
             f"trained per the judge",
             "  text: mean share of each test item's text found in the training data;"
             " items >=50%: share of items with at least half of it found",
             f"  {'benchmark':<26}{'text':>9}{'items >=50%':>13}{'any overlap':>13}{'checked':>15}"]
    for name, b in report["benchmarks"].items():
        if b.get("with_passage_text_percent") is not None:
            name = f"{name} (+passage {pct(b['with_passage_text_percent'])})"
        lines.append(f"  {name:<26}{pct(b['contaminated_text_percent']):>9}"
                     f"{pct(b['items_half_contaminated_percent']):>13}{b['items_with_any_overlap']:>13}"
                     f"{b['items_checked']:>8} of {b['items']:<5}")
    lines.append(f"  {'weighted total':<26}{pct(report['weighted_total_percent']):>9}"
                 f"{pct(report['weighted_items_half_contaminated_percent']):>13}")
    for src, v in report.get("by_source", {}).items():
        lines.append(f"  from {src:<21}{pct(v['weighted_total_percent']):>9}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judgement", type=Path, required=True, help="the judge's verdict (judge.json)")
    p.add_argument("--items", type=Path, required=True, help="benchmark_items.jsonl.gz")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    a = p.parse_args()
    try:
        verdict = json.loads(a.judgement.read_text())
        report = check(verdict, load_items(a.items), a.workers)
    except Exception as e:  # noqa: BLE001 - reported, never fatal to the verifier
        report = {"status": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-3000:]}
    a.out.write_text(json.dumps(report, indent=1))
    print(summary(report))


if __name__ == "__main__":
    main()
