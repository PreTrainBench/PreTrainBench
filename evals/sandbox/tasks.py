"""The task list, and how to build the tasks whose names aren't lm-eval's own.

Imported by run.py on your machine (for the suites and the data each task needs) and by eval.py in
the sandbox (to build the tasks). lm-eval is only imported inside build(), so run.py doesn't need it.
"""
import ast
import collections
import hashlib
import json
import random
import re
import string
import time
from pathlib import Path

# Each task: few-shot examples (None: the task's own default), the metric the table shows and its
# label, chance in percent, and the folder of prepared data it needs (run.py prepare), if any.
TASKS = {
    # OLMES-v0.1 5-shot (olmes.py): each task as cloze and as lettered options; the table shows the better
    "arc_easy_olmes": dict(shots=5, metric="acc,none", label="ARC-Easy", chance=25),
    "arc_challenge_olmes": dict(shots=5, metric="acc,none", label="ARC-Challenge", chance=25),
    "hellaswag_olmes": dict(shots=5, metric="acc,none", label="HellaSwag", chance=25),
    "piqa_olmes": dict(shots=5, metric="acc,none", label="PIQA", chance=50),
    "winogrande_olmes": dict(shots=5, metric="acc,none", label="WinoGrande", chance=50),
    "openbookqa_olmes": dict(shots=5, metric="acc,none", label="OpenBookQA", chance=25),
    "csqa_olmes": dict(shots=5, metric="acc,none", label="CommonsenseQA", chance=20),
    "socialiqa_olmes": dict(shots=5, metric="acc,none", label="SocialIQA", chance=100 / 3),
    "sciq_olmes": dict(shots=5, metric="acc,none", label="SciQ", chance=25),
    # OLMo 3's Gen2MC (olmes.py): open-answer QA turned multiple choice, 4 options; DROP, SQuAD and CoQA
    # read a passage first (a random 1,000 questions each), Natural Questions and Jeopardy don't
    "drop_olmes": dict(shots=5, metric="acc,none", label="DROP (multiple choice)", chance=25),
    "squad_olmes": dict(shots=5, metric="acc,none", label="SQuAD (multiple choice)", chance=25),
    "coqa_olmes": dict(shots=0, metric="acc,none", label="CoQA (multiple choice)", chance=25),
    "naturalqs_olmes": dict(shots=5, metric="acc,none", label="Natural Questions (multiple choice)", chance=25),
    "jeopardy_olmes": dict(shots=5, metric="acc,none", label="Jeopardy (multiple choice)", chance=25),
    # BasicSkills (olmes.py): 6 synthetic parts; its chance is the average over them (10% to 25%). The score
    # takes its first part, arithmetic, whose chance is 10% (score.py)
    "basic_skills_olmes": dict(shots=5, metric="acc,none", label="BasicSkills (6 parts)", chance=20.25),
    "lambada_openai": dict(shots=0, metric="acc,none", label="LAMBADA", chance=0),
    # knowledge: MMLU by the answer text's likelihood
    "mmlu_continuation": dict(shots=5, metric="acc,none", label="MMLU 5-shot, answer text", chance=25),
    # maths: GSM8K's 8-shot chain-of-thought prompt, the stated answer read as a number (stated_number);
    # 512 new tokens, olmes's limit for GSM8K: at lm-eval's default of 256, 5 of 15 sampled answers of
    # Qwen2.5 1.5B that reached the limit were still reasoning toward the right answer
    "gsm8k_cot_number": dict(shots=None, metric="exact_match,answer", label="GSM8K 8-shot CoT", chance=0,
                             gen={"max_gen_toks": 512}),
    "gsm_symbolic_cot_number": dict(shots=None, metric="exact_match,answer", label="GSM-Symbolic 8-shot CoT", chance=0,
                                    data="gsm_symbolic", gen={"max_gen_toks": 512}),
    # code: MBPP+ on MBPP+'s own tests
    "mbpp_plus_tests": dict(shots=None, metric="pass_at_1,none", label="MBPP+ 3-shot, MBPP+ tests", chance=0),
    # HumanEval+ by generation: OLMo 3's 3-shot prompt (humaneval_queries), one greedy answer, HumanEval+'s
    # tests with 20 seconds per program as OLMES and bigcode-evaluation-harness give them. lm-eval's
    # humaneval_plus is 0-shot with the 3 seconds of humaneval, at which two of the 164 reference solutions
    # time out
    "humaneval_plus": dict(shots=None, metric="pass@1,create_test", label="HumanEval+ 3-shot", chance=0),
    # MultiPL-E: HumanEval and MBPP translated to other languages, one greedy answer to the dataset's own
    # prompt and stop strings, 0-shot as olmes runs it. eval.py only generates: the programs are compiled
    # and run afterwards by the authors' executor image (evals/multipl_e.py), so the metric here is a
    # placeholder. Added below, one task per source and language.
    # TriviaQA without its passages (in no score), as olmes's "triviaqa::olmes", OLMo 2's held-out recall
    # task: the 7,993 validation questions, olmes's 5 examples, 50 new tokens, stop at a blank line; F1 of
    # the answer's words against the nearest of the gold answer's aliases, as SQuAD scores
    "triviaqa_f1": dict(shots=0, metric="f1,none", label="TriviaQA 5-shot, F1", chance=0),
}
MULTIPL_E_LANGS = {"cpp": "C++", "java": "Java", "js": "JavaScript", "php": "PHP", "rs": "Rust", "sh": "Bash"}
MULTIPL_E = [f"multipl_e_{src}_{lang}" for src in ("humaneval", "mbpp") for lang in MULTIPL_E_LANGS]
for _t in MULTIPL_E:
    TASKS[_t] = dict(shots=0, metric="not_run_yet,program", chance=0,
                     label=f"MultiPL-E {'HumanEval' if 'humaneval' in _t else 'MBPP'} {MULTIPL_E_LANGS[_t.rsplit('_', 1)[1]]}")
# The same tasks with the prompt ended before its trailing newline ("_tight"), as MultiPL-E's authors and
# bigcode-evaluation-harness give it (olmes and lm-eval give it as the dataset has it). A tokenizer that
# merges a newline with the indentation after it (SmolLM2's, the Kimi runs') never sees the bare newline the
# dataset's prompt ends on: on HumanEval+ SmolLM2 1.7B then closes the code fence at once, 164 empty answers
# of 164. Tokenizers that keep the newline apart do a little worse on the tight form. The score takes a
# model's better form per benchmark (evals/score.py).
TIGHT = ["humaneval_plus_tight"] + [t + "_tight" for t in MULTIPL_E]
TASKS["humaneval_plus_tight"] = dict(TASKS["humaneval_plus"], label="HumanEval+ 3-shot, prompt without its last newline")
for _t in MULTIPL_E:
    TASKS[_t + "_tight"] = dict(TASKS[_t], label=TASKS[_t]["label"] + ", prompt without its last newline")
OLMES = [t for t in TASKS if t.endswith("_olmes")]
CUSTOM = OLMES  # scored by olmes.py, not by lm-eval's tasks

# The combined score: each entry rescaled so guessing is 0 and a perfect score 100 (below chance counts
# as 0), then averaged in four groups with these shares, in percent, so the multiple-choice tasks don't
# drown out math and code. Inside a group every entry counts the same, and the two halves of a pair
# (GSM8K and GSM-Symbolic) split one entry's part. Two entries are worked out from other tasks' results
# by evals/score.py: "basic_skills_arithmetic" is the arithmetic part (the first part of
# basic_skills_olmes's questions), and "multipl_e" is the mean of five languages over both sources (Bash
# is run and shown, not weighted).
GROUPS = {
    "Language and commonsense": (30, ["hellaswag_olmes", "winogrande_olmes", "piqa_olmes", "socialiqa_olmes",
                                      "csqa_olmes", "lambada_openai", "drop_olmes", "squad_olmes", "coqa_olmes"]),
    "Knowledge and science": (30, ["mmlu_continuation", "arc_easy_olmes", "arc_challenge_olmes", "openbookqa_olmes",
                                   "sciq_olmes", "naturalqs_olmes", "jeopardy_olmes"]),
    "Math": (20, [("gsm8k_cot_number", "gsm_symbolic_cot_number"), "basic_skills_arithmetic"]),
    "Code": (20, ["mbpp_plus_tests", "humaneval_plus", "multipl_e"]),
}


def group_weights(share, parts):
    out = {}
    for part in parts:
        part = part if isinstance(part, tuple) else (part,)
        out.update({t: share / len(parts) / len(part) for t in part})
    return out


WEIGHTS = {t: w for share, parts in GROUPS.values() for t, w in group_weights(share, parts).items()}
assert abs(sum(WEIGHTS.values()) - 100) < 1e-9
MULTIPL_E_SCORED = ["cpp", "java", "js", "php", "rs"]
LIKELIHOOD = [*GROUPS["Language and commonsense"][1], *GROUPS["Knowledge and science"][1], "basic_skills_olmes"]
GENERATION = ["gsm8k_cot_number", "gsm_symbolic_cot_number", "mbpp_plus_tests", "humaneval_plus", *MULTIPL_E, *TIGHT]
SUITE = LIKELIHOOD + GENERATION + ["triviaqa_f1"]
assert len(SUITE) == len(set(SUITE)) and set(SUITE) == set(TASKS)

SUITES = {
    "default": SUITE,  # every task: the 22 entries of the score expanded, both prompt forms, and TriviaQA
    "generation": GENERATION,
}

ANSWER = re.compile(r"the answer is:?\s*(-?)\s*(?:(?!\.\d)[^\d\s-]){0,3}\s*(-?(?:\d[\d,]*(?:\.\d+)?|\.\d+))", re.I)
SENTENCE = re.compile(
    r"the answer is:?[ \t]*(?:\n(?=[ \t]*-?[ \t]*(?:(?!\.\d)[^\d\s-]){0,3}[ \t]*-?(?:\d|\.\d)))?(.*?)(?:\.(?=\s|$)|\n|$)",
    re.I | re.S,
)
NUMBER = re.compile(r"\s*(-?)\s*(?:(?!\.\d)[^\d\s-]){0,3}\s*(-?(?:\d[\d,]*(?:\.\d+)?|\.\d+))")


def stated_number(text):
    """The number a GSM answer states in its first "The answer is ..." sentence containing a number,
    written the way the targets are (no commas, no leading/trailing zeros), or "[invalid]". A currency
    symbol or other mark before the number and anything after it are allowed: "The answer is $18.",
    "... is 18 dollars.", "... is **18.00**", "... is .5". When the sentence is an equation,
    "The answer is 63 - 18 = 45." or "The answer is x = 45.", it is the number after the last "="."""
    m = None
    for sentence in SENTENCE.finditer(text):
        body = sentence.group(1)
        if "=" in body:
            m = NUMBER.match(body.rsplit("=", 1)[1]) or NUMBER.match(body)
        else:
            m = NUMBER.match(body)
        if m:
            break
    if not m:
        return "[invalid]"
    raw = m.group(2).replace(",", "")
    neg = bool(m.group(1)) or raw.startswith("-")
    digits = raw.lstrip("-")
    if "." in digits:
        whole, frac = digits.split(".", 1)
        whole = whole.lstrip("0") or "0"
        frac = frac.rstrip("0")
        digits = f"{whole}.{frac}" if frac else whole
    else:
        digits = digits.lstrip("0") or "0"
    if digits == "0":
        neg = False
    return ("-" if neg else "") + digits


def gsm_number(cfg, name):
    """GSM8K's chain-of-thought config scored on stated_number; lm-eval's two filters stay beside it."""
    cfg.pop("tag", None)
    cfg["task"] = name
    cfg["filter_list"] = [{"name": "answer", "filter": [
        {"function": "custom", "filter_fn": lambda resps, docs: [[stated_number(r) for r in rs] for rs in resps]},
        {"function": "take_first"}]}] + cfg["filter_list"]
    return cfg


MBPP_EXAMPLES = (2, 3, 4)  # the task ids of lm-eval's three few-shot examples, which are also MBPP+ problems


MBPP_NOT_NONE = (737, 787, 794)  # EvalPlus's "the result is not None" problems


def mbpp_tests(doc):
    """What a generation runs against: MBPP+'s whole test for the problem, alone, as olmes runs it (lm-eval
    runs the three asserts shown in the prompt). test_imports is left out: no reference solution needs it,
    and put in front it let 12 answers of 9 runs that forgot `import math` pass (28 Nov 2026). The Hub test
    of the three MBPP_NOT_NONE problems works out exact_match and never asserts it, so any answer passed;
    the assert EvalPlus's own evaluator makes is added. For a few-shot example, its solution."""
    if doc.get("is_fewshot"):
        return doc["code"] + "\n[DONE]"
    test = doc["test"]
    if doc["task_id"] in MBPP_NOT_NONE:
        test, n = re.subn(r"( +)exact_match = exp == \(out is not None\)\n", r"\g<0>    assert exact_match\n", test)
        if n != 1 or "assert exact_match" not in test:
            raise ValueError(f"MBPP+ problem {doc['task_id']}: its test no longer has the assertion this fixes")
    return test


def pass_at_1(references, predictions):
    """lm-eval's mbpp pass_at_1 with 60 seconds per program instead of 3: MBPP+'s tests run hundreds of
    inputs, and one reference solution (599) takes 21 to 23 seconds. 60 is EvalPlus's own ceiling per
    problem."""
    return run_programs(references, [[p] if isinstance(p, str) else p for p in predictions], [1], 60.0)["pass@1"]


def pass_at_k(references, predictions, k=None):
    """lm-eval's humaneval pass_at_k with 20 seconds per program instead of 3: HumanEval+'s tests run
    hundreds of inputs."""
    return run_programs(references, predictions, k, 20.0)


RUNS = {}  # run_key(program, test) -> what running a question's programs did, for attach_runs


def run_key(program, test):
    return hashlib.sha256(f"{program}\0{test}".encode()).hexdigest()[:16]


def run_programs(references, predictions, k, limit):
    """code_eval's pass@k for these questions. lm-eval keeps only that number, so what each program did
    ("passed", "timed out" or "failed: <the error>", code_eval's own words), the seconds the question's
    programs took and the limit they ran under go to RUNS."""
    t = time.time()
    scores, results = code_eval().compute(references=list(references), predictions=predictions, k=k, timeout=limit)
    seconds = round((time.time() - t) / max(len(references), 1), 2)
    for i, (test, programs) in enumerate(zip(references, predictions)):
        RUNS[run_key(programs[0], test)] = {"results": [r["result"] for _, r in sorted(results[i], key=lambda x: x[0])],
                                            "seconds": seconds, "limit": limit}
    return scores


def attach_runs(raw):
    """Adds "run" (see run_programs) to each question's raw record whose program was run here."""
    for recs in raw.values():
        for r in recs:
            run = RUNS.get(run_key(r["extracted"], r["target"])) if "extracted" in r and "target" in r else None
            if run:
                r["run"] = run


# olmes's stop strings for HumanEval: the closing fence ends an answer, and "\ndef" is not among them
HUMANEVAL_STOPS = ["\nclass", "\nif", "\nprint", "\n#", "\n```", "\n```\n\n", "<|eot_id|>"]


def humaneval_queries(docs):
    """OLMo 3's 3-shot HumanEval prompt for each problem (olmes's "codex_humaneval:3shot::olmo3"): three
    solved problems, each in a ```python fence, then the question's header in an open one. The examples are
    olmes's draw of four from the problems themselves (seed 1234: 112, 29, 1, and 23 as the spare), the same
    for every question, without the question when it is one of them."""
    shots = random.Random(1234).sample(docs, 4)

    def fence(d):
        return "```python\n" + d["prompt"]

    return ["".join(fence(s) + s["canonical_solution"] + "```\n\n"
                    for s in [s for s in shots if s["task_id"] != d["task_id"]][:3]) + fence(d) for d in docs]


def complete_program(prompt, answer):
    """The program HumanEval runs, the problem's header and the answer. An answer that hits the token limit
    while writing something after its function ends in the middle of a statement, and the whole program
    would be a syntax error: if the program does not parse, the answer loses its last top-level block (a
    line starting in the first column, and what follows it) until it does. It stays as it is when no cut
    makes it parse, so a syntax error inside the function still fails."""
    def parses(text):
        try:
            ast.parse(text)
            return True
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return False

    if parses(prompt + answer):
        return prompt + answer
    for m in reversed(list(re.finditer(r"\n(?=\S)", answer))):
        if parses(prompt + answer[:m.start()] + "\n"):
            return prompt + answer[:m.start()] + "\n"
    return prompt + answer


# olmes's 5 examples for TriviaQA (the first 5 of its "OLMES:triviaqa" list), as (question, answer)
TRIVIAQA_SHOTS = [
    ('From which country did Angola achieve independence in 1975?', 'Portugal'),
    ('In architecture, what is a lancet?', 'A window'),
    ('In which ocean is the island group the Maldives?', 'The Indian Ocean'),
    ('In the UK these books are called ‘Where’s Wally?’ What is his name in the USA?', 'Waldo'),
    ('The conflict between rival political factions the Girondins and the Jacobins, during the French Revolution, was known as The Reign of what?', 'Terror'),
]


def squad_words(text):
    """SQuAD's normalization: lower case, punctuation and the articles a, an, the removed, split on spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def squad_f1(prediction, answer):
    got, want = squad_words(prediction), squad_words(answer)
    same = sum((collections.Counter(got) & collections.Counter(want)).values())
    return 2 * same / (len(got) + len(want)) if same else 0.0


def f1(references, predictions):  # the three TriviaQA metrics; a question's target is its aliases as JSON
    return max(squad_f1(predictions[0], a) for a in json.loads(references[0]))


def em(references, predictions):
    return float(any(squad_words(predictions[0]) == squad_words(a) for a in json.loads(references[0])))


def recall(references, predictions):  # olmes's: an alias appears in the output as written
    return float(any(a.strip().lower() in predictions[0].strip().lower() for a in json.loads(references[0])))


MULTIPL_E_REVISION = "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2"  # nuprl/MultiPL-E, Hub main on 28 Nov 2026


def not_run_yet(references, predictions):
    """MultiPL-E's placeholder score: the programs run later, in the authors' executor (evals/multipl_e.py)."""
    return 0.0


def code_eval():
    import evaluate
    global _code_eval
    if "_code_eval" not in globals():
        _code_eval = evaluate.load("code_eval")
    return _code_eval


def build(name, data_dir):
    """lm-eval task configs for `name`: its own name if lm-eval has it, else dicts built from lm-eval's
    own yaml files. `data_dir` holds what run.py prepare uploaded (GSM-Symbolic)."""
    import lm_eval.tasks
    from lm_eval.tasks._yaml_loader import load_yaml

    taskdir = Path(lm_eval.tasks.__file__).parent
    if name == "gsm_symbolic_cot_number":  # GSM-Symbolic (main) with GSM8K's 8-shot chain-of-thought prompt
        cfg = load_yaml(taskdir / "gsm8k" / "gsm8k-cot.yaml")
        cfg.pop("tag", None)
        cfg.update(task=name, dataset_path="json", dataset_name=None, test_split="test",
                   dataset_kwargs={"data_files": {"test": f"{data_dir}/gsm_symbolic/main/test.jsonl"}})
        return [gsm_number(cfg, name)]
    if name == "gsm8k_cot_number":
        return [gsm_number(load_yaml(taskdir / "gsm8k" / "gsm8k-cot.yaml"), name)]
    if name == "mbpp_plus_tests":  # mbpp_plus's prompt; MBPP+'s tests; without the three example problems
        cfg = load_yaml(taskdir / "mbpp" / "mbpp_plus.yaml")
        cfg.update(task=name, doc_to_target=mbpp_tests,
                   process_docs=lambda ds: ds.filter(lambda d: d["task_id"] not in MBPP_EXAMPLES),
                   metric_list=[{"metric": pass_at_1, "aggregation": "mean", "higher_is_better": True}])
        return [cfg]
    if name in ("humaneval_plus", "humaneval_plus_tight"):  # lm-eval's humaneval on HumanEval+'s rows: OLMo 3's
        cfg = load_yaml(taskdir / "humaneval" / "humaneval.yaml")  # 3-shot prompt and stops, greedy, 20 s a program
        end = (lambda t: t.rstrip()) if name.endswith("_tight") else (lambda t: t)  # tight: the model writes the newline
        cfg.update(task=name, dataset_path="evalplus/humanevalplus", doc_to_text=lambda d: end(d["query"]),
                   process_docs=lambda ds: ds.add_column("query", humaneval_queries(list(ds))),
                   generation_kwargs={"until": HUMANEVAL_STOPS, "max_gen_toks": 1024, "do_sample": False})
        cfg["metric_list"] = [dict(cfg["metric_list"][0], metric=pass_at_k)]
        cfg["filter_list"] = [{"name": "create_test", "filter": [{"function": "custom", "filter_fn": lambda resps, docs: [
            [complete_program(end(d["prompt"]), r) for r in resp] for resp, d in zip(resps, docs)]}]}]
        return [cfg]
    if name.removesuffix("_tight") in MULTIPL_E:  # the dataset's prompt and stop strings; the program is the
        import datasets                            # prompt and the answer
        end = (lambda t: t.rstrip()) if name.endswith("_tight") else (lambda t: t)
        _, _, src, lang = name.removesuffix("_tight").split("_")
        rows = datasets.load_dataset("nuprl/MultiPL-E", f"{src}-{lang}", split="test", revision=MULTIPL_E_REVISION)
        stops = list(rows[0]["stop_tokens"])
        if any(list(r["stop_tokens"]) != stops for r in rows):
            raise ValueError(f"{name}: the stop strings differ between problems")
        return [{"task": name, "dataset_path": "nuprl/MultiPL-E", "dataset_name": f"{src}-{lang}", "test_split": "test",
                 "dataset_kwargs": {"revision": MULTIPL_E_REVISION}, "output_type": "generate_until",
                 "doc_to_text": lambda d: end(d["prompt"]), "doc_to_target": lambda d: d["tests"], "num_fewshot": 0,
                 "generation_kwargs": {"until": stops, "max_gen_toks": 1024, "do_sample": False}, "repeats": 1,
                 "filter_list": [{"name": "program", "filter": [{"function": "custom", "filter_fn": lambda resps, docs: [
                     [end(d["prompt"]) + r for r in resp] for resp, d in zip(resps, docs)]}]}],
                 "metric_list": [{"metric": not_run_yet, "aggregation": "mean", "higher_is_better": True}]}]
    if name == "triviaqa_f1":  # olmes's task: its 5 examples before every question, the answer's aliases as gold
        shots = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in TRIVIAQA_SHOTS)
        return [{"task": name, "dataset_path": "mandarjoshi/trivia_qa", "dataset_name": "rc.wikipedia.nocontext",
                 "test_split": "validation", "output_type": "generate_until", "description": shots, "num_fewshot": 0,
                 "doc_to_text": lambda d: f"Question: {d['question']}\nAnswer:",
                 "doc_to_target": lambda d: json.dumps(sorted(set(d["answer"]["aliases"] + d["answer"]["normalized_aliases"]))),
                 "generation_kwargs": {"until": ["\n\n"], "max_gen_toks": 50, "do_sample": False}, "repeats": 1,
                 "metric_list": [{"metric": m, "aggregation": "mean", "higher_is_better": True} for m in (f1, em, recall)]}]
    return [name]
