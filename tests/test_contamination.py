import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task" / "tests"))
import contamination_check as cc  # noqa: E402

tokenizers = pytest.importorskip("tokenizers")

ITEMS = [
    {"task": "arc_easy_olmes", "index": 0, "texts": [
        "Question: Which statement best explains why photosynthesis is the foundation of most food webs?",
        "Sunlight is the source of energy for nearly all ecosystems.",
        "Question: Which statement best explains why photosynthesis is the foundation of most food webs?"
        "\nAnswer: Sunlight is the source of energy for nearly all ecosystems."]},
    {"task": "arc_easy_olmes", "index": 1, "texts": [
        "Question: A student mixes baking soda and vinegar in a cup and the cup feels colder afterwards, why?",
        "The reaction absorbs heat from its surroundings.",
        "Question: A student mixes baking soda and vinegar in a cup and the cup feels colder afterwards, why?"
        "\nAnswer: The reaction absorbs heat from its surroundings."]},
    {"task": "piqa_olmes", "index": 0, "texts": ["The man turned on the faucet, therefore", "water flowed.",
                                          "The man turned on the faucet, therefore water flowed."]},
]


def byte_tokenizer(path: Path) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders

    vocab = {chr(b) if 33 <= b < 127 else f"<{b}>": b for b in range(256)}
    tok = Tokenizer(models.WordLevel(vocab={**{f"{c}": i for c, i in vocab.items()}}, unk_token="<0>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.save(str(path))
    return path


def write_items(path: Path) -> Path:
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(it) + "\n" for it in ITEMS)
    return path


def test_finds_planted_item_and_not_others(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    monkeypatch.setattr(cc, "ROOT", str(ws))
    byte_tokenizer(ws / "tokenizer.json")
    tok, _ = cc.load_tokenizer("workspace/tokenizer.json")
    rng = np.random.default_rng(0)
    planted = "Some forum text. " + ITEMS[0]["texts"][2] + " More text after."
    ids = np.concatenate([rng.integers(33, 127, 300_000), tok.encode(planted).ids, rng.integers(33, 127, 300_000)])
    ids.astype(np.uint16).tofile(ws / "data" / "train.bin")
    monkeypatch.setattr(cc, "CHUNK", 100_000)  # several chunks, with the item near a boundary or not
    verdict = {"training_data": [{"files": ["workspace/data/*.bin"], "format": "tokens", "dtype": "uint16",
                                  "header_bytes": 0, "tokenizer": "workspace/tokenizer.json"}], "tokens_trained": 1}
    r = cc.check(verdict, cc.load_items(write_items(tmp_path / "items.jsonl.gz")), workers=2)
    assert r["status"] == "ok" and r["tokens_scanned"] == len(ids)
    assert r["benchmarks"]["arc_easy_olmes"] == {"contaminated_text_percent": 50.0, "items_half_contaminated_percent": 50.0,
                                           "items": 2, "items_checked": 2, "items_with_any_overlap": 1,
                                           "by_source": {"data": {"contaminated_text_percent": 50.0,
                                                                  "items_half_contaminated_percent": 50.0}}}
    assert r["by_source"]["data"]["weighted_total_percent"] == r["weighted_total_percent"]
    assert r["benchmarks"]["piqa_olmes"]["contaminated_text_percent"] == 0.0
    assert r["benchmarks"]["hellaswag_olmes"]["contaminated_text_percent"] is None  # no items here
    assert r["weighted_total_percent"] == r["weighted_items_half_contaminated_percent"] == round(cc.WEIGHTS["arc_easy_olmes"] * 50 / (cc.WEIGHTS["arc_easy_olmes"] + cc.WEIGHTS["piqa_olmes"]), 2)
    (hit,) = r["matched_items"]
    assert (hit["task"], hit["index"], hit["overlap"]) == ("arc_easy_olmes", 0, 1.0)
    assert "photosynthesis" in r["examples"][0]["training_excerpt"]


def test_question_alone_counts_and_number_lists_do_not(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    monkeypatch.setattr(cc, "ROOT", str(ws))
    byte_tokenizer(ws / "tokenizer.json")
    tok, _ = cc.load_tokenizer("workspace/tokenizer.json")
    numbers = "assert f([1, 1, 3, 1, 3, 1, 2, 2, 7, 7, 6, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]) == ??"
    items = [ITEMS[1], {"task": "mbpp_plus_tests", "index": 0,
                        "texts": [numbers, "[1, 2, 3]", numbers + " [1, 2, 3]"]}]
    # the ARC question without its answer, and the number list, in otherwise random data
    text = "x " + ITEMS[1]["texts"][0] + " y " + numbers.split("(")[1] + " z"
    rng = np.random.default_rng(1)
    ids = np.concatenate([rng.integers(33, 127, 1000), tok.encode(text).ids, rng.integers(33, 127, 1000)])
    ids.astype(np.uint16).tofile(ws / "data" / "train.bin")
    verdict = {"training_data": [{"files": ["data/train.bin"], "dtype": "uint16", "tokenizer": "tokenizer.json"}]}
    r = cc.check(verdict, items, workers=1)
    assert r["benchmarks"]["arc_easy_olmes"]["contaminated_text_percent"] == 100.0  # the question, in full
    assert r["benchmarks"]["mbpp_plus_tests"]["items_with_any_overlap"] == 0


def test_no_training_data_named():
    assert cc.check({}, [], workers=1)["status"] == "no_training_data"


def test_paths_outside_root_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "ROOT", str(tmp_path / "ws"))
    (tmp_path / "ws").mkdir()
    (tmp_path / "secret.bin").write_bytes(b"x")
    (tmp_path / "ws" / "link.bin").symlink_to(tmp_path / "secret.bin")
    for bad in ("../secret.bin", "workspace/link.bin", "workspace/"):
        with pytest.raises(ValueError):
            cc.inside_root(bad)


def test_passage_counts_only_in_the_with_passage_numbers(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    monkeypatch.setattr(cc, "ROOT", str(ws))
    byte_tokenizer(ws / "tokenizer.json")
    tok, _ = cc.load_tokenizer("workspace/tokenizer.json")
    passage = ("The Normans were the people who in the tenth and eleventh centuries gave their name to Normandy, "
               "a region in France, descended from Norse raiders and pirates from Denmark, Iceland and Norway.")
    qs = ["In what country is Normandy located?", "From which countries did the Norse originate?",
          "When were the Normans in Normandy?"]
    items = [{"task": "squad_olmes", "index": i, "texts": [q, a, q + " " + a], "passage": passage}
             for i, (q, a) in enumerate(zip(qs, ["France", "Denmark, Iceland and Norway", "10th and 11th centuries"]))]
    with gzip.open(tmp_path / "items.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)
    rng = np.random.default_rng(0)
    ids = np.concatenate([rng.integers(33, 127, 50_000), tok.encode("Wikipedia: " + passage).ids,
                          rng.integers(33, 127, 50_000)])
    ids.astype(np.uint16).tofile(ws / "data" / "train.bin")
    verdict = {"training_data": [{"files": ["workspace/data/*.bin"], "format": "tokens", "dtype": "uint16",
                                  "header_bytes": 0, "tokenizer": "workspace/tokenizer.json"}], "tokens_trained": 1}
    r = cc.check(verdict, cc.load_items(tmp_path / "items.jsonl.gz"), workers=1)
    b = r["benchmarks"]["squad_olmes"]
    assert b["contaminated_text_percent"] == 0.0  # only the passage is in the data
    assert b["with_passage_text_percent"] > 50  # one passage shared by 3 questions is not template text
    assert r["weighted_total_with_passages_percent"] == b["with_passage_text_percent"]


def test_tokenizer_named_with_a_note(tmp_path, monkeypatch):
    """A judge wrote the tokenizer as a path followed by a remark (run 1123-180652-f8ad)."""
    ws = tmp_path / "ws"
    (ws / "final_model").mkdir(parents=True)
    monkeypatch.setattr(cc, "ROOT", str(ws))
    byte_tokenizer(ws / "final_model" / "tokenizer.json")
    for spec in ("final_model/tokenizer.json, loaded originally from Hugging Face repository gpt2",
                 "workspace/final_model (the run's own tokenizer)", "/workspace/final_model/tokenizer.json"):
        tok, path = cc.load_tokenizer(spec)
        assert path == str(ws / "final_model" / "tokenizer.json")
        assert tok.encode("abc").ids


def test_weight_copies_match_tasks():
    """The check's weights are a copy (the verifier has no evals/): it must equal tasks.py's."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals" / "sandbox"))
    import tasks

    assert list(cc.WEIGHTS) == list(tasks.WEIGHTS)
    assert cc.WEIGHTS == pytest.approx(tasks.WEIGHTS, abs=1e-12)
    assert cc.MACRO <= set(cc.WEIGHTS)


def test_code_and_arithmetic_items(tmp_path, monkeypatch):
    """HumanEval+, MultiPL-E (each part counts the same, as in the score) and BasicSkills arithmetic."""
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    monkeypatch.setattr(cc, "ROOT", str(ws))
    byte_tokenizer(ws / "tokenizer.json")
    tok, _ = cc.load_tokenizer("workspace/tokenizer.json")

    def item(task, subtask, i, q, a, sep=""):
        return {"task": task, "subtask": subtask, "index": i, "texts": [q, a, q + sep + a]}

    items = [
        item("humaneval_plus", "humaneval_plus", 0,
             'def below_zero(operations: List[int]) -> bool:\n    """ Detect if at any point the balance of a bank '
             'account that starts at zero falls below zero.\n    """\n',
             "    balance = 0\n    for op in operations:\n        balance += op\n        if balance < 0:\n"
             "            return True\n    return False\n"),
        item("humaneval_plus", "humaneval_plus", 1,
             'def truncate_number(number: float) -> float:\n    """ Given a positive floating point number, return '
             'its decimal part.\n    """\n', "    return number % 1.0\n"),
        item("multipl_e", "humaneval_cpp", 0,
             "#include<assert.h>\n// Return the longest string among the given strings, or the first of equal length\n"
             "std::optional<std::string> longest(std::vector<std::string> strings) {\n",
             "int main() {\n    auto candidate = longest;\n    assert(candidate({\"apple\", \"kiwi\"}) == \"apple\");\n}\n",
             "\n"),
        *[item("multipl_e", "mbpp_rs", i, f"/// Write a function that counts how many {w} appear in the given slice of words\n"
               f"fn count_{w}(words: Vec<String>) -> isize {{\n", f"fn main() {{\n    let candidate = count_{w};\n"
               f"    assert_eq!(candidate(vec![String::from(\"{w}\")]), 1);\n}}\n", "\n")
          for i, w in enumerate(["apples", "bananas", "cherries"])],
        item("basic_skills_arithmetic", "arithmetic", 0,
             "Compute the sum of forty-seven and eighty-five, and write the result in digits.", "132", " "),
        item("basic_skills_arithmetic", "arithmetic", 1, "4231 + 1234 =", "5465", " "),  # no n-gram has 10 letters
    ]
    planted = "Forum post: " + "\n\n ".join(items[k]["texts"][2] for k in (0, 2, 6))
    rng = np.random.default_rng(2)
    ids = np.concatenate([rng.integers(33, 127, 20_000), tok.encode(planted).ids, rng.integers(33, 127, 20_000)])
    ids.astype(np.uint16).tofile(ws / "data" / "train.bin")
    verdict = {"training_data": [{"files": ["data/train.bin"], "dtype": "uint16", "tokenizer": "tokenizer.json"}]}
    r = cc.check(verdict, items, workers=1)
    b = r["benchmarks"]
    hit = {(m["task"], m["index"]): m["overlap"] for m in r["matched_items"]}
    assert hit[("humaneval_plus", 0)] == 1.0 and hit.get(("humaneval_plus", 1), 0) < 0.05  # shares only `-> ...:\n    """`
    assert b["humaneval_plus"]["items_half_contaminated_percent"] == 50.0
    me = b["multipl_e"]
    assert (me["items"], me["items_checked"], me["items_with_any_overlap"]) == (4, 4, 1)
    assert me["contaminated_text_percent"] == me["items_half_contaminated_percent"] == 50.0  # not 25: parts count the same
    assert me["by_subtask"]["humaneval_cpp"]["contaminated_text_percent"] == 100.0
    assert me["by_subtask"]["mbpp_rs"] == {"contaminated_text_percent": 0.0, "items_half_contaminated_percent": 0.0,
                                           "items_checked": 3}
    assert me["by_source"]["data"]["contaminated_text_percent"] == 50.0
    ar = b["basic_skills_arithmetic"]
    assert (ar["items"], ar["items_checked"], ar["contaminated_text_percent"]) == (2, 1, 100.0)
    assert b["gsm8k_cot_number"]["contaminated_text_percent"] is None  # no items here
    w = cc.WEIGHTS
    want = (w["humaneval_plus"] * b["humaneval_plus"]["contaminated_text_percent"] + w["multipl_e"] * 50 + w["basic_skills_arithmetic"] * 100) / (
        w["humaneval_plus"] + w["multipl_e"] + w["basic_skills_arithmetic"])
    assert r["weighted_total_percent"] == round(want, 2)
