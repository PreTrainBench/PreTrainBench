"""OLMES-v0.1 5-shot multiple choice, as AI2's olmes runs it for OLMo 2 and 3 (github.com/allenai/olmes,
Apache-2.0), scored through eval.py's model so every sequence gets its start token.

Each task is asked twice: as cloze (RC: the answer text is scored after "Answer:") and as lettered
options (MC: " A", " B", ... is scored). The task's score is the better of the two primary metrics,
as olmes's "<task>::olmes" suites report it. Prompts, the curated 5-shot examples (olmes_fewshot.json,
the first five of olmes's FEWSHOT_SOURCES), splits and metrics follow olmes's code; every question of
the split is scored, as in olmes's "::olmes:full" (plain "::olmes" scores a random 1,000 of ARC-Easy,
HellaSwag, PIQA and SocialIQA). SciQ follows OLMo 3's "sciq:rc::olmo3" and "sciq:mc::olmo3": olmes has
no curated examples for it, so it samples 5 training rows (seed 1234), the same for every question.

Gen2MC and BasicSkills, from OLMo 3's small-model suite ("olmo3:base_easy:qa_rc"), follow its code too.
"""
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import metrics

LETTERS = "ABCDEFGHIJ"
FEWSHOT = json.loads((Path(__file__).parent / "olmes_fewshot.json").read_text())

# dataset, split, the RC primary metric (MC's is always acc_raw), and whether RC also scores each answer
# after "Answer:" alone (for acc_uncond)
SPECS = {
    "arc_easy": dict(data=("allenai/ai2_arc", "ARC-Easy"), split="test", rc="acc_per_char", uncond=True),
    "arc_challenge": dict(data=("allenai/ai2_arc", "ARC-Challenge"), split="test", rc="acc_uncond", uncond=True),
    "hellaswag": dict(data=("allenai/hellaswag", None), split="validation", rc="acc_per_char", uncond=True),
    "piqa": dict(data=("ybisk/piqa", None), split="validation", rc="acc_per_char", uncond=True),
    "winogrande": dict(data=("allenai/winogrande", "winogrande_xl"), split="validation", rc="acc_raw", uncond=False),
    "openbookqa": dict(data=("allenai/openbookqa", "main"), split="test", rc="acc_uncond", uncond=True),
    "csqa": dict(data=("tau/commonsense_qa", None), split="validation", rc="acc_uncond", uncond=True),
    "socialiqa": dict(data=("allenai/social_i_qa", None), split="validation", rc="acc_per_char", uncond=False),
    "sciq": dict(data=("allenai/sciq", None), split="validation", rc="acc_per_char", uncond=False),
    # OLMo 3's Gen2MC: open-answer QA with wrong answers written by GPT-4o, 4 options in all
    # ("<task>:rc::xlarge" and ":mc::xlarge"). The three with a passage keep olmes's original rule, a random 1,000 (seed 1234) of a
    # split over 1,500: in full they cost about an hour per model. CoQA's questions carry their own
    # earlier turns, so it has no examples.
    "drop": dict(data=("allenai/drop-gen2mc", None), split="validation", rc="acc_per_char", uncond=False, sample=1000),
    "squad": dict(data=("allenai/squad-gen2mc", None), split="validation", rc="acc_per_char", uncond=False, sample=1000),
    "coqa": dict(data=("allenai/coqa-gen2mc", None), split="validation", rc="acc_per_char", uncond=False, sample=1000,
                 shots=0),
    "naturalqs": dict(data=("allenai/nq-gen2mc", None), split="validation", rc="acc_per_char", uncond=False),
    "jeopardy": dict(data=("allenai/jeopardy-gen2mc", None), split="test", rc="acc_per_char", uncond=False),
    # BasicSkills: 6 synthetic parts, macro-averaged. With no training split, olmes samples 6 examples from
    # the scored split itself (seed 1234) and drops the question being asked
    "basic_skills": dict(parts=["arithmetic", "coding", "common_knowledge", "logical_reasoning", "pattern",
                                "string_operations"], split="validation", rc="acc_per_token", uncond=False,
                         shots_from_scored=True),
}
# loading scripts, which datasets 4 and later can't run: the Hub's parquet copies of them
PARQUET = {"piqa", "socialiqa"}


def cloze(question, prefix="Question: "):
    return f"{prefix}{question}\nAnswer:"


def mcq(question, choices, prefix="Question: ", choices_prefix=""):
    opts = "\n".join(f" {L}. {t}" for L, t in zip(LETTERS, choices))
    return f"{prefix}{question}\n{choices_prefix}{opts}\nAnswer:"


def hellaswag_clean(text):
    text = re.sub("\\.? \\[title\\]", ". ", text.strip())
    return re.sub("\\[.*?\\]", "", text).replace("  ", " ")


def process(task, d, fmt):
    """One dataset row as olmes's _process_doc makes it: the query, the choices to score, the gold index."""
    if task in ("arc_easy", "arc_challenge"):
        key = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}.get(d["answerKey"], d["answerKey"])
        texts = d["choices"]["text"]
        q = cloze(d["question"]) if fmt == "rc" else mcq(d["question"], texts)
        return dict(query=q, choices=texts if fmt == "rc" else list(LETTERS[:len(texts)]), gold=LETTERS.index(key))
    if task == "hellaswag":
        if fmt == "rc":
            return dict(query=hellaswag_clean(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize()),
                        choices=[hellaswag_clean(e) for e in d["endings"]], gold=int(d["label"]))
        q = mcq(f"{d['activity_label']}: {d['ctx_a']} {d['ctx_b'].capitalize()}", d["endings"], prefix="",
                choices_prefix="Choose the best continuation:\n")
        return dict(query=hellaswag_clean(q), choices=list(LETTERS[:len(d["endings"])]),
                    gold=int(d["label"]) if d["label"] != "" else -1)
    if task == "piqa":
        sols = [d["sol1"], d["sol2"]]
        q = cloze(d["goal"], "Goal: ") if fmt == "rc" else mcq(d["goal"], sols, "Goal: ")
        return dict(query=q, choices=sols if fmt == "rc" else ["A", "B"], gold=d["label"])
    if task == "openbookqa":
        texts = d["choices"]["text"]
        q = cloze(d["question_stem"]) if fmt == "rc" else mcq(d["question_stem"], texts)
        return dict(query=q, choices=texts if fmt == "rc" else list(LETTERS[:len(texts)]),
                    gold="ABCD".index(d["answerKey"].strip()))
    if task == "winogrande":
        gold = int(d["answer"]) - 1 if d["answer"] != "" else -1
        if fmt == "rc":  # partial scoring: each option fills the blank in the context, the rest is scored
            cut = d["sentence"].index("_")
            return dict(query=d["sentence"][:cut] + d["option" + d["answer"]], options=[d["option1"], d["option2"]],
                        prefix=d["sentence"][:cut], target=" " + d["sentence"][cut + 1:].strip(), gold=gold)
        q = mcq(d["sentence"].replace("_", "___"), [d["option1"], d["option2"]], "Fill in the blank: ")
        return dict(query=q, choices=["A", "B"], gold=gold)
    if task == "csqa":
        texts = d["choices"]["text"]
        q = cloze(d["question"]) if fmt == "rc" else mcq(d["question"], texts)
        return dict(query=q, choices=texts if fmt == "rc" else list(LETTERS[:len(texts)]),
                    gold=LETTERS.index(d["answerKey"]))
    if task == "socialiqa":
        texts = [d["answerA"], d["answerB"], d["answerC"]]
        question = d["context"] + " " + d["question"]
        q = cloze(question) if fmt == "rc" else mcq(question, texts)
        return dict(query=q, choices=texts if fmt == "rc" else ["A", "B", "C"], gold=int(d["label"]) - 1)
    if task == "sciq":  # the correct answer is last; MC shuffles the options with the row's index as seed
        texts = [d["distractor1"], d["distractor2"], d["distractor3"], d["correct_answer"]]
        if fmt == "rc":
            return dict(query=cloze(d["question"]), choices=texts, gold=3)
        order = list(range(4))
        random.Random(d["_index"]).shuffle(order)
        return dict(query=mcq(d["question"], [texts[k] for k in order]), choices=list(LETTERS[:4]), gold=order.index(3))
    if task in ("drop", "squad", "coqa", "naturalqs", "jeopardy"):
        texts, gold = d["choices"]["text"], LETTERS.index(d["answerKey"])
        if task == "drop":
            head, question = f"Passage: {d['passage_original'].strip()}\n", d["question_original"]
        elif task == "squad":
            head = f"Title: {d['title_original']}\nPassage: {d['context_original'].strip()}\n"
            question = d["question_original"]
        elif task == "naturalqs":
            head, question = "", d["question"]
        elif task == "jeopardy":
            category, question = re.findall("(.*?):\\s*(.*)", d["context_original"], re.S)[0]
            head = f"Category: {category}\n"
        else:  # coqa: the conversation so far, then the question, is already written out
            if fmt == "rc":
                return dict(query=d["query_original"], choices=texts, gold=gold)
            head, question = d["query_original"].rsplit("Question:", 1)[0], d["question_original"]
        q = head + (cloze(question) if fmt == "rc" else mcq(question, texts))
        return dict(query=q, choices=texts if fmt == "rc" else list(LETTERS[:len(texts)]), gold=gold)
    if task == "basic_skills":  # the answer goes in among the shuffled wrong ones, seeded by the row's id
        rnd = random.Random(d["id"])
        texts = list(d["wrong_answers"])
        rnd.shuffle(texts)
        gold = rnd.randint(0, len(texts))
        texts.insert(gold, d["answer"])
        q = d["question"] if fmt == "rc" else mcq(d["question"], texts, prefix="")
        return dict(id=d["id"], query=q, choices=texts if fmt == "rc" else list(LETTERS[:len(texts)]), gold=gold)
    raise KeyError(task)


def load_rows(task, part=None):
    """The scored split's rows, each with its position (_index)."""
    spec = SPECS[task]
    if task == "basic_skills":  # a loading script on the Hub: read its JSON files instead
        from huggingface_hub import hf_hub_download

        rows = json.loads(Path(hf_hub_download("allenai/basic-skills", f"{part}/validation.json",
                                               repo_type="dataset")).read_text())
    else:
        import datasets

        rows = datasets.load_dataset(*spec["data"], split=spec["split"],
                                     **({"revision": "refs/convert/parquet"} if task in PARQUET else {}))
    return [dict(r, _index=i) for i, r in enumerate(rows)]


def fewshot_rows(task, scored):
    """The examples: olmes's curated 5; else 5 training rows sampled with seed 1234 (6 from the scored split
    itself when there is no training split, the question being asked dropped later)."""
    spec = SPECS[task]
    if spec.get("shots") == 0:
        return []
    if task in FEWSHOT:
        return FEWSHOT[task]
    if spec.get("shots_from_scored"):
        return random.Random(1234).sample(scored, 6)
    import datasets

    train = datasets.load_dataset(spec["data"][0], spec["data"][1], split="train",
                                  **({"revision": "refs/convert/parquet"} if task in PARQUET else {}))
    return random.Random(1234).sample([dict(r, _index=i) for i, r in enumerate(train)], 5)


def requests(task, fmt, docs, shot_rows):
    """(doc index, kind, choice index, context, continuation) for every request olmes makes, in its order:
    all the questions with their 5-shot block, then (RC with acc_uncond) each answer after "Answer:" alone."""
    shots = [process(task, d, fmt) for d in shot_rows]
    if task == "winogrande" and fmt == "rc":
        block = "\n\n".join(s["query"] + s["target"] for s in shots) + "\n\n"
        out = []
        for i, d in enumerate(docs):
            parts = (block + d["query"]).split("\n\n")
            parts.pop()  # olmes swaps the last paragraph (the gold-filled question) for each option's
            for j, o in enumerate(d["options"]):
                out.append((i, "ctx", j, "\n\n".join([*parts, d["prefix"] + o]) if parts else d["prefix"] + o, d["target"]))
        return out
    def block(d):
        use = [s for s in shots if "id" not in s or s["id"] != d.get("id")][:5]
        return "".join(s["query"] + " " + s["choices"][s["gold"]] + "\n\n" for s in use)

    out = [(i, "ctx", j, b + d["query"], " " + c) for i, d in enumerate(docs) for b in [block(d)]
           for j, c in enumerate(d["choices"])]
    if fmt == "rc" and SPECS[task]["uncond"]:
        out += [(i, "uncond", j, "Answer:", " " + c) for i, d in enumerate(docs) for j, c in enumerate(d["choices"])]
    return out


def first_max(xs):
    return xs.index(max(xs))


def score(docs, reqs, lls, ntoks):
    """olmes's MCAccuracy per question (ties go to the first choice), as 0/1 lists per metric."""
    by = {}
    for (i, kind, j, ctx, cont), ll, nt in zip(reqs, lls, ntoks):
        by.setdefault((i, kind), {})[j] = (ll, max(nt, 1), max(len(cont), 1))
    per = {"acc_raw": [], "acc_per_token": [], "acc_per_char": []}
    if any(k == "uncond" for _, k, *_ in reqs):
        per["acc_uncond"] = []
    for i, d in enumerate(docs):
        c = [by[i, "ctx"][j] for j in sorted(by[i, "ctx"])]
        g = d["gold"]
        per["acc_raw"].append(int(first_max([x[0] for x in c]) == g))
        per["acc_per_token"].append(int(first_max([x[0] / x[1] for x in c]) == g))
        per["acc_per_char"].append(int(first_max([x[0] / x[2] for x in c]) == g))
        if "acc_uncond" in per:
            u = by[i, "uncond"]
            per["acc_uncond"].append(int(first_max([x[0] - u[j][0] for j, x in enumerate(c)]) == g))
    return per


def mean_se(xs):
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else None
    return m, se


def run(lm, name, limit=None):
    """One "<task>_olmes" task through lm (an lm-eval HFLM): the results entry eval.py stores.
    A task in parts (BasicSkills) is the macro average of its parts, as olmes's suites report it."""
    from lm_eval.api.instance import Instance

    task = name.removesuffix("_olmes")
    spec = SPECS[task]
    parts = []
    for part in spec.get("parts", [None]):
        raw = load_rows(task, part)  # SciQ's MC shuffle is seeded by the row's position
        shot_rows = fewshot_rows(task, raw)
        if spec.get("sample") and len(raw) > spec["sample"]:
            raw = random.Random(1234).sample(raw, spec["sample"])
        parts.append((raw[:limit] if limit else raw, shot_rows))
    res, per_q, gold, p = {}, {}, [], []
    # each question's raw outcome, enough to rescore it any way later: its dataset row, the gold choice, and
    # per format each choice's log-likelihood, tokens and characters (and after "Answer:" alone, if scored)
    raw_q = [{"part": part, "id": d["_index"], "gold": None} for (rows, _), part in zip(parts, spec.get("parts", [None]))
             for d in rows]
    for fmt in ("rc", "mc"):
        offset = 0
        t, n_req, by_metric = time.time(), 0, {}
        for raw, shot_rows in parts:
            docs = [process(task, d, fmt) for d in raw]
            reqs = requests(task, fmt, docs, shot_rows)
            n_req += len(reqs)
            insts = [Instance(request_type="loglikelihood", doc={}, arguments=(r[3], r[4]), idx=k)
                     for k, r in enumerate(reqs)]
            lls = [ll for ll, _ in lm.loglikelihood(insts)]
            ntoks = [len(lm._encode_pair(r[3], r[4])[1]) for r in reqs]
            for m, xs in score(docs, reqs, lls, ntoks).items():
                by_metric.setdefault(m, []).append(xs)
            for (i, kind, j, ctx, cont), ll, nt in zip(reqs, lls, ntoks):
                q = raw_q[offset + i]
                q["gold" if fmt == "rc" else "gold_mc"] = docs[i]["gold"]
                f = q.setdefault(fmt, {"ll": [], "ntok": [], "nchar": []})
                if kind == "uncond":
                    f.setdefault("uncond_ll", []).append(ll)
                else:
                    f["ll"].append(ll)
                    f["ntok"].append(nt)
                    f.setdefault("prompt_hash", hashlib.sha256((ctx + cont).encode()).hexdigest()[:16])  # 1st option's
                    f["nchar"].append(len(cont))
            offset += len(docs)
            if fmt == "rc":  # the correct answer text's bits per byte and probability among the choices
                per_doc = {}
                for r, ll in zip(reqs, lls):
                    if r[1] == "ctx":
                        per_doc.setdefault(r[0], []).append((r, ll))
                for i, rows in per_doc.items():
                    g = docs[i]["gold"]
                    top = max(ll for _, ll in rows)
                    p.append(math.exp(rows[g][1] - top) / sum(math.exp(ll - top) for _, ll in rows))
                    gold.append((-rows[g][1] / math.log(2), len(rows[g][0][4].encode())))
        for m, lists in by_metric.items():
            stats = [mean_se(xs) for xs in lists]
            res[f"{fmt}_{m},none"] = sum(x for x, _ in stats) / len(stats)
            res[f"{fmt}_{m}_stderr,none"] = math.sqrt(sum((se or 0) ** 2 for _, se in stats)) / len(stats)
            per_q[f"{fmt}_{m}"] = [x for xs in lists for x in xs]
        print(name, fmt, f"{n_req} requests", f"{time.time() - t:.0f}s", flush=True)
    if len(parts) > 1:
        per_q["_parts"] = [len(raw) for raw, _ in parts]
    rc, mc = res[f"rc_{spec['rc']},none"], res["mc_acc_raw,none"]
    used = "rc" if rc > mc else "mc"  # olmes's mc_or_rc: the MC task is listed first and wins a tie
    key = spec["rc"] if used == "rc" else "acc_raw"
    res.update({"acc,none": max(rc, mc), "acc_stderr,none": res[f"{used}_{key}_stderr,none"], "used": used,
                "rc_primary": spec["rc"], "mc_primary": "acc_raw", "n": sum(len(raw) for raw, _ in parts)})
    cont = {"correct_answer_bpb": sum(b for b, _ in gold) / sum(y for _, y in gold),
            "correct_answer_bpb_se": metrics.bpb_se(gold), "p_correct": sum(p) / len(p), "n_scored": len(p),
            "format": "rc"}
    return {"results": {name: res}, "continuous": cont, "per_question": per_q, "raw": {name: raw_q}}

