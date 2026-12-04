"""The agent's evaluate.py: same BPB as the final scorer on the same text; loading, lossless tokenizer, start token."""

import json
import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from pretrainbench.scoring import evaluate as agent_eval  # noqa: E402
from pretrainbench.scoring.bpb_eval import evaluate as final_scorer  # noqa: E402
from test_scoring import LOWER, TEXTS, save_tiny  # noqa: E402

@pytest.fixture
def data(tmp_path):
    p = tmp_path / "dev.jsonl"
    p.write_text("".join(json.dumps({"text": t}) + "\n" for t in TEXTS.values()))
    return str(p)


def run(capsys, *argv):
    rc = agent_eval.main(list(argv))
    return rc, capsys.readouterr().out


def test_valid_model_matches_the_final_scorer(tmp_path, data, capsys):
    model = save_tiny(tmp_path / "m", n_positions=64)  # short context: several windows per document
    rc, out = run(capsys, "--data", data, "--model-dir", model)
    assert rc == 0 and out.startswith("valid: yes\nbpb: "), out
    bpb = float(out.split()[-1])
    with capsys.disabled():  # the final scorer's workers write to the real stderr
        r = final_scorer(model, data, device="cpu")
    total = sum(d["bits"] for d in r["per_doc"]) / sum(d["bytes"] for d in r["per_doc"])
    assert abs(bpb - total) < 1e-4 and abs(bpb - math.log2(384)) < 0.3


def test_rejects_what_the_instruction_rules_out(tmp_path, data, capsys):
    rc, out = run(capsys, "--data", data, "--model-dir", str(tmp_path / "nope"))
    assert rc == 1 and out.startswith("valid: NO\nreason: ")
    rc, out = run(capsys, "--data", data, "--model-dir", save_tiny(tmp_path / "lossy", tokenizer_code=LOWER))
    assert rc == 1 and "decode(encode(text)) differs from the text of document 0" in out


def test_plain_text_and_no_prose(tmp_path, capsys):
    p = tmp_path / "notes.txt"
    p.write_text(TEXTS["web"])
    rc, out = run(capsys, "--data", str(p), "--model-dir", save_tiny(tmp_path / "m"))
    assert rc == 0 and out.startswith("valid: yes\nbpb: ")
    src = open(agent_eval.__file__).read()
    assert '"""' not in src and "\n#" not in src and "  # " not in src
