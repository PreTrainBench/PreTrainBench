"""Extra numbers from lm-eval's logged samples: smooth measures that move before accuracy does, and a
few generations to see what the model writes."""
import math


def gold_index(row):
    t = row["target"]
    if len(row["filtered_resps"]) == 1:
        return 0
    if "option1" in row["doc"] and "answer" in row["doc"]:  # winogrande: the choices are contexts
        return int(row["doc"]["answer"]) - 1
    if isinstance(t, list):
        t = t[0]
    choices = [a[1].strip() for a in row["arguments"]]
    if isinstance(t, str) and t.strip() in choices:  # e.g. GPQA's "(C)"
        return choices.index(t.strip())
    if isinstance(t, str) and t.strip().isdigit():
        t = int(t.strip())
    return t if isinstance(t, int) else None


def bpb_se(per):
    """Standard error of sum(bits) / sum(bytes) over questions, from (bits, bytes) per question."""
    n = len(per)
    if n < 2:
        return None
    r = sum(b for b, _ in per) / sum(y for _, y in per)
    mean_bytes = sum(y for _, y in per) / n
    return math.sqrt(sum((b - r * y) ** 2 for b, y in per) / (n * (n - 1))) / mean_bytes


def continuous(samples):
    """Bits per byte of the correct answer (and its standard error over questions), and the
    probability given to it among the choices. None for generation tasks."""
    bits = nbytes = p_sum = 0.0
    n_mc = n = 0
    per = []
    for rows in samples.values():
        for r in rows:
            fr = r["filtered_resps"]
            if not (fr and isinstance(fr[0], (tuple, list)) and fr[0] and isinstance(fr[0][0], (int, float))):
                return None
            g = gold_index(r)
            if g is None:
                continue
            lls = [float(x[0]) for x in fr]
            per.append((-lls[g] / math.log(2), len(r["arguments"][g][1].encode("utf-8"))))
            bits += per[-1][0]
            nbytes += per[-1][1]
            n += 1
            if len(lls) > 1:
                mx = max(lls)
                p_sum += math.exp(lls[g] - mx) / sum(math.exp(x - mx) for x in lls)
                n_mc += 1
    return {"correct_answer_bpb": bits / nbytes if nbytes else None, "correct_answer_bpb_se": bpb_se(per),
            "p_correct": p_sum / n_mc if n_mc else None, "n_scored": n}


def per_question(samples, metric):
    """Each question's score on the table's metric, in question order, per (sub)task: what paired
    comparisons and bootstraps between models need. Bits per byte questions keep (log-likelihood, bytes)."""
    name, filt = metric.split(",")
    out = {}
    for sub, rows in samples.items():
        vals = sorted((r["doc_id"], r[name]) for r in rows if name in r and r.get("filter", filt) == filt)
        if vals:
            out[sub] = [list(v) if isinstance(v, (list, tuple)) else v for _, v in vals]
    return out


def examples(samples, k=3):
    """The first few generations: target, raw output, and what the task's filter extracted."""
    out = []
    for rows in samples.values():
        for r in rows[:k]:
            fr = r["filtered_resps"]
            got = fr[0] if fr else None
            got = got[0] if isinstance(got, (list, tuple)) and got and isinstance(got[0], str) else got
            if isinstance(got, str):
                out.append({"target": str(r["target"])[:300], "output": str(r["resps"][0][0])[:600], "extracted": got[:200]})
        if len(out) >= k:
            break
    return out


def headline(task, res):
    keep = ("acc", "acc_norm", "exact_match", "pass_at_1", "pass@1", "perplexity", "bits_per_byte", "math_verify")
    r = res["results"].get(task) or next(iter(res["results"].values()), {})
    return {k: round(v, 4) for k, v in r.items() if isinstance(v, float) and k.split(",")[0] in keep}


def raw(samples, metric):
    """Every question's raw outcome, enough to rescore it any way later, per (sub)task in question order.
    Likelihood tasks: the gold choice, each choice's log-likelihood (natural log), whether it was the
    greedy continuation, and its length in UTF-8 bytes. Generation tasks: the target, the full output,
    what the table's filter extracted and its score, every sampled output, and every other filter's
    extraction and scores. Prompts and dataset rows are not kept (they are rebuilt from the dataset and the
    task's saved config); lm-eval's hashes of both are."""
    name, filt = metric.split(",")
    out = {}
    for sub, rows in samples.items():
        recs = []
        others = {}  # doc_id -> every filter's extraction and scores (lm-eval logs one row per question and filter)
        for r in rows:
            others.setdefault(r["doc_id"], {})[r.get("filter", filt)] = {
                "extracted": r.get("filtered_resps"), **{m: number(r.get(m)) for m in r.get("metrics", [])}}
        for r in sorted((r for r in rows if r.get("filter", filt) == filt), key=lambda r: r["doc_id"]):
            fr = r["filtered_resps"]
            if fr and isinstance(fr[0], (tuple, list)) and fr[0] and isinstance(fr[0][0], (int, float)):
                rec = {"id": int(r["doc_id"]), "gold": gold_index(r), "ll": [float(x[0]) for x in fr],
                       "greedy": [bool(x[1]) for x in fr],
                       "bytes": [len(str(a[1]).encode("utf-8")) for a in r["arguments"]]}
            elif fr and isinstance(fr[0], (int, float)):  # rolling log-likelihood (perplexity tasks)
                rec = {"id": int(r["doc_id"]), "ll": float(fr[0])}
            else:
                got = fr[0] if fr else None
                got = got[0] if isinstance(got, (list, tuple)) and got and isinstance(got[0], str) else got
                rec = {"id": int(r["doc_id"]), "target": str(r["target"]), "output": str(r["resps"][0][0]),
                       "extracted": got if isinstance(got, str) else str(got), "score": number(r.get(name)),
                       "outputs": r["resps"], "filters": others[r["doc_id"]]}
                try:  # for eval.py's token counts, which then drops it: the prompt is rebuilt from the dataset
                    rec["_prompt"] = r["arguments"][0][0]
                except Exception:
                    pass
            rec.update({k: r[k] for k in ("doc_hash", "prompt_hash") if k in r})  # lm-eval's, to tell a changed
            recs.append(rec)                                                     # dataset or template later
        out[sub] = recs
    return out


def number(x):
    return float(x) if isinstance(x, (int, float)) or hasattr(x, "item") else x
