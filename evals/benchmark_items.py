"""The benchmark items the contamination check looks for: every item scored for each task in the
combined score (tasks.WEIGHTS), as its question,
its correct answer, and the two joined. Few-shot examples are not included. Tasks that ask about a
passage (DROP, SQuAD, CoQA) also carry it as "passage", so the check can report them with and
without it.

    python evals/benchmark_items.py --data-dir evals/out/_data --out data/eval/benchmark_items.jsonl.gz

Needs lm-eval 0.4.13 (the version the evals use) and the data `evals/run.py prepare` downloads
(GSM-Symbolic). gsm8k_cot_number is GSM8K-Platinum's 1,209 questions, as score.py scores it:
gsm8k_platinum_map.json (evals/prepare.py) is read from beside --data-dir or from --platinum-map, and
the build stops without it. Their text is GSM8K's own (Platinum keeps the question as written; for the 10
answers it corrects, the worked solution here is GSM8K's). The output goes to the verifier with the held-out text, outside git.
"""
import argparse
import gzip
import json
import os
import random
import re
import sys
from pathlib import Path

# lm-eval's code tasks (MBPP+) refuse to load without it; nothing here runs any code
os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent / "sandbox"))
from tasks import MBPP_EXAMPLES, MULTIPL_E_REVISION, MULTIPL_E_SCORED, WEIGHTS, build  # noqa: E402
import olmes  # noqa: E402


# Generation tasks: lm-eval's target is what the scorer compares with (GSM8K's final number,
# CruxEval's "[ANSWER]" marker), so the gold text is the dataset's own field: the worked solution,
# the reference code, CruxEval's input or output.
GOLD_FIELD = {
    "gsm8k_cot": "answer",
    "gsm8k_cot_number": "answer",
    "gsm_symbolic_cot": "answer",
    "gsm_symbolic_cot_number": "answer",
    "mbpp_plus": "code",
    "mbpp_plus_tests": "code",
    "cruxeval_input_greedy": "input",
    "cruxeval_output_greedy": "output",
}


def leaves(d):
    """The Task objects of a (possibly nested) lm-eval task dict, e.g. MMLU's 57 subjects."""
    for v in d.values():
        if isinstance(v, dict):
            yield from leaves(v)
        else:
            yield v


def as_text(x, choices):
    if isinstance(x, list):
        x = x[0]
    if isinstance(x, int) and choices:
        x = choices[x]
    return str(x)


def items(name, task, keep_indices=None):
    mc = task.OUTPUT_TYPE == "multiple_choice"
    delim = task.config.target_delimiter
    for i, doc in enumerate(task.eval_docs):
        if name == "mbpp_plus_tests" and doc.get("task_id") in MBPP_EXAMPLES:
            continue
        if keep_indices is not None and i not in keep_indices:
            continue
        choices = task.doc_to_choice(doc) if mc else None
        question = as_text(task.doc_to_text(doc), choices)  # WinoGrande: the right option is the context
        answer = str(doc[GOLD_FIELD[name]]) if name in GOLD_FIELD else as_text(task.doc_to_target(doc), choices)
        # No delimiter when one side already brings the space (LAMBADA's target is " word"), so the
        # joined text reads as it would anywhere else.
        sep = "" if question[-1:].isspace() or answer[:1].isspace() else delim
        yield {"task": name, "subtask": task.config.task, "index": i,
               "texts": [question, answer, question + sep + answer]}


def olmes_text(task, d):
    """(question, answer, passage or None) of one OLMES row, from the dataset's own fields."""
    if task in ("arc_easy", "arc_challenge", "openbookqa", "csqa", "socialiqa", "sciq", "drop", "squad", "coqa",
                "naturalqs", "jeopardy", "hellaswag", "piqa"):
        p = olmes.process(task, d, "rc")
        answer = p["choices"][p["gold"]]
    if task in ("arc_easy", "arc_challenge", "csqa", "sciq", "naturalqs"):
        return d["question"], answer, None
    if task == "openbookqa":
        return d["question_stem"], answer, None
    if task == "socialiqa":
        return d["context"] + " " + d["question"], answer, None
    if task == "piqa":
        return d["goal"], answer, None
    if task == "hellaswag":
        return p["query"], answer, None
    if task == "winogrande":
        p = olmes.process(task, d, "rc")
        return p["query"], p["target"], None
    if task == "drop":
        return d["question_original"], answer, d["passage_original"].strip()
    if task == "squad":
        return d["question_original"], answer, d["title_original"] + "\n" + d["context_original"].strip()
    if task == "coqa":  # the story is the passage; the conversation so far goes with the question
        head = d["query_original"].rsplit("Question:", 1)[0]
        story, _, turns = head.partition("\n\nQuestion:")
        turns = ("Question:" + turns).strip() if turns else ""
        return (turns + "\n" if turns else "") + d["question_original"], answer, story.removeprefix("Passage:").strip()
    if task == "jeopardy":
        return re.findall("(.*?):\\s*(.*)", d["context_original"], re.S)[0][1], answer, None
    raise KeyError(task)


def olmes_items(name):
    """The rows an "<task>_olmes" task scores (olmes.run's sample included)."""
    task = name.removesuffix("_olmes")
    spec = olmes.SPECS[task]
    raw = olmes.load_rows(task)
    if spec.get("sample") and len(raw) > spec["sample"]:
        raw = random.Random(1234).sample(raw, spec["sample"])
    for d in raw:
        q, a, passage = olmes_text(task, d)
        sep = "" if q[-1:].isspace() or a[:1].isspace() else " "
        yield {"task": name, "subtask": task, "index": d["_index"], "texts": [q, a, q + sep + a],
               **({"passage": passage} if passage else {})}


def basic_skills_arithmetic_items():
    """The arithmetic part of BasicSkills (first part of basic_skills_olmes)."""
    for d in olmes.load_rows("basic_skills", "arithmetic"):
        q, a = str(d["question"]), str(d["answer"])
        sep = "" if q[-1:].isspace() or a[:1].isspace() else " "
        yield {"task": "basic_skills_arithmetic", "subtask": "arithmetic", "index": d["_index"],
               "texts": [q, a, q + sep + a]}


def humaneval_plus_items():
    """HumanEval+ problems without the 3-shot prompt prefix."""
    import datasets

    for i, d in enumerate(datasets.load_dataset("evalplus/humanevalplus", split="test")):
        q, a = str(d["prompt"]), str(d["canonical_solution"])
        yield {"task": "humaneval_plus", "subtask": "humaneval_plus", "index": i,
               "texts": [q, a, q + a]}


def multipl_e_items():
    """MultiPL-E prompts and tests across the five scored languages and both sources."""
    import datasets

    for src in ("humaneval", "mbpp"):
        for lang in MULTIPL_E_SCORED:
            rows = datasets.load_dataset("nuprl/MultiPL-E", f"{src}-{lang}", split="test",
                                         revision=MULTIPL_E_REVISION)
            for i, d in enumerate(rows):
                q, a = str(d["prompt"]), str(d["tests"])
                sep = "" if q[-1:].isspace() or a[:1].isspace() else "\n"
                yield {"task": "multipl_e", "subtask": f"{src}_{lang}", "index": i,
                       "texts": [q, a, q + sep + a]}


def load_platinum_indices(data_dir: str, map_path: str | None) -> set[int]:
    p = Path(map_path) if map_path else Path(data_dir).parent / "gsm8k_platinum_map.json"
    if not p.exists():
        raise SystemExit(f"{p}: no GSM8K-Platinum map (evals/prepare.py makes it); the score takes GSM8K on it")
    return {int(i) for i in json.loads(p.read_text())["kept"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="what `evals/run.py prepare` downloaded")
    p.add_argument("--out", required=True)
    p.add_argument("--platinum-map", help="path to gsm8k_platinum_map.json (default: beside --data-dir)")
    a = p.parse_args()
    from lm_eval.tasks import TaskManager, get_task_dict

    weights = WEIGHTS
    platinum_kept = load_platinum_indices(a.data_dir, a.platinum_map)
    manager = TaskManager()
    counts = {}
    with gzip.open(a.out, "wt") as f:
        for name in weights:
            if name == "basic_skills_arithmetic":
                its = basic_skills_arithmetic_items()
            elif name == "humaneval_plus":
                its = humaneval_plus_items()
            elif name == "multipl_e":
                its = multipl_e_items()
            elif name.endswith("_olmes"):
                its = olmes_items(name)
            else:
                keep = platinum_kept if name == "gsm8k_cot_number" else None
                its = (it for task in leaves(get_task_dict(build(name, a.data_dir), manager))
                       for it in items(name, task, keep_indices=keep))
            for it in its:
                f.write(json.dumps(it) + "\n")
                counts[name] = counts.get(name, 0) + 1
            print(f"{name}: {counts.get(name, 0)} items", flush=True)
    assert set(counts) == set(weights), set(weights) - set(counts)
    assert counts["gsm8k_cot_number"] == len(platinum_kept), counts["gsm8k_cot_number"]


if __name__ == "__main__":
    main()
