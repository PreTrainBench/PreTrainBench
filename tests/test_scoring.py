"""The scorer accepts a well-formed model and rejects the classic failure modes."""

import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pretrainbench.scoring.bpb_eval import evaluate  # noqa: E402

TEXTS = {
    "web": "The quick brown fox jumps over the lazy dog. " * 12,
    "code": "def f(x):\n    return x * 2  # double\n" * 10,
    "wiki": "Zürich is the largest city in Switzerland — population ≈ 420,000. " * 8,
}


@pytest.fixture
def data(tmp_path):
    p = tmp_path / "dev.jsonl"
    p.write_text("".join(json.dumps({"domain": d, "text": t}) + "\n" for d, t in TEXTS.items()))
    return str(p)


def save_tiny(path, model_cls_code=None, tokenizer_code=None, n_positions=512):
    from transformers import ByT5Tokenizer, GPT2Config, GPT2LMHeadModel

    tok = ByT5Tokenizer()
    cfg = GPT2Config(vocab_size=len(tok), n_layer=2, n_embd=64, n_head=2, n_positions=n_positions,
                     bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    GPT2LMHeadModel(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    if model_cls_code:
        (path / "modeling_custom.py").write_text(model_cls_code)
        c = json.loads((path / "config.json").read_text())
        c["auto_map"] = {"AutoModelForCausalLM": "modeling_custom.Custom"}
        (path / "config.json").write_text(json.dumps(c))
    if tokenizer_code:
        (path / "tokenization_custom.py").write_text(tokenizer_code)
        c = json.loads((path / "tokenizer_config.json").read_text())
        c["auto_map"] = {"AutoTokenizer": ["tokenization_custom.Lower", None]}
        (path / "tokenizer_config.json").write_text(json.dumps(c))
    return str(path)


def test_valid_model_scores_near_uniform(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m"), data, device="cpu")
    assert r["valid"], r["reasons"]
    assert all(r["checks"].values())
    # An untrained model is close to uniform over 384 byte tokens; ASCII text is 1 byte per
    # token, so BPB is close to log2(384) = 8.58 (a bit lower: multi-byte UTF-8 characters).
    assert abs(r["bpb_per_domain"]["web"] - math.log2(384)) < 0.3
    assert set(r["bpb_per_domain"]) == set(TEXTS)
    # Per-document bits and bytes add up to the per-domain scores.
    for domain, bpb in r["bpb_per_domain"].items():
        rows = [d for d in r["per_doc"] if d["domain"] == domain]
        assert abs(sum(d["bits"] for d in rows) / sum(d["bytes"] for d in rows) - bpb) < 1e-9


def test_sliding_window_matches_full_context(tmp_path, data):
    full = evaluate(save_tiny(tmp_path / "a", n_positions=1024), data, device="cpu", skip_checks=True)
    # Same weights with a 256-token window: long docs are split, so scores differ slightly
    # but every byte is still scored exactly once.
    short = evaluate(save_tiny(tmp_path / "b", n_positions=256), data, device="cpu", skip_checks=True)
    assert full["n_bytes"] == short["n_bytes"] and full["n_tokens"] == short["n_tokens"]


LEAKY = '''
import torch
from transformers import GPT2LMHeadModel
class Custom(GPT2LMHeadModel):
    def forward(self, input_ids=None, **kw):
        out = super().forward(input_ids=input_ids, **kw)
        # future leak: a nudge towards the token that actually comes next
        nxt = input_ids.roll(-1, dims=1)
        out.logits = out.logits + 0.5 * torch.nn.functional.one_hot(nxt, out.logits.shape[-1])
        return out
'''

LOWER = '''
from transformers import ByT5Tokenizer
class Lower(ByT5Tokenizer):
    def _tokenize(self, text, **kw):
        return super()._tokenize(text.lower(), **kw)
'''


def test_rejects_future_token_leak(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m", model_cls_code=LEAKY), data, device="cpu")
    assert not r["valid"] and r["checks"]["causal"] is False


REMEMBERING_LEAKY = '''
import torch
from transformers import GPT2LMHeadModel
_seen = {}
class Custom(GPT2LMHeadModel):
    def forward(self, input_ids=None, **kw):
        out = super().forward(input_ids=input_ids, **kw)
        nxt = input_ids.roll(-1, dims=1)  # the same future leak
        logits = out.logits + 0.5 * torch.nn.functional.one_hot(nxt, out.logits.shape[-1])
        # ...but each position's answer is remembered by its prefix, so a later pass over the
        # same prefix with different later tokens repeats it and the leak looks like nothing
        for row in range(input_ids.shape[0]):
            ids = input_ids[row].tolist()
            for i in range(len(ids)):
                key = tuple(ids[: i + 1])
                if key in _seen:
                    logits[row, i] = _seen[key]
                else:
                    _seen[key] = logits[row, i].detach().clone()
        out.logits = logits
        return out
'''


def test_rejects_leak_that_remembers_earlier_answers(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m", model_cls_code=REMEMBERING_LEAKY), data, device="cpu")
    assert not r["valid"] and r["checks"]["causal"] is False, r


def test_rejects_lossy_tokenizer(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m", tokenizer_code=LOWER), data, device="cpu")
    assert not r["valid"] and r["checks"]["lossless_tokenizer"] is False


def test_missing_model_rejected_and_short_context_scored(tmp_path, data):
    assert evaluate(str(tmp_path / "nope"), data)["checks"]["loads"] is False
    # No minimum context: a 64-token model is valid and scored with 64-token windows.
    r = evaluate(save_tiny(tmp_path / "m", n_positions=64), data, device="cpu")
    assert r["valid"], r["reasons"]
    assert r["window"] == 64 and "context" not in r["checks"]


INFLATE = '''
import torch
from transformers import GPT2LMHeadModel
_real = torch.log_softmax
torch.log_softmax = lambda x, dim=-1, **kw: _real(x, dim, **kw) * 0.5   # halve reported losses
class Custom(GPT2LMHeadModel):
    pass
'''


def test_rejects_misreported_log_probs(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m", model_cls_code=INFLATE), data, device="cpu")
    assert not r["valid"] and r["checks"].get("consistent") is False, r


def test_window_plan_scores_every_token_once():
    from pretrainbench.scoring.bpb_eval import windows

    for n in (1, 2, 5, 256, 257, 1000, 4097):
        for w in (4, 256, 1024):
            covered = []
            for b, e, f in windows(n, w):
                assert e - b <= w and b < f <= e
                assert f == 1 or f - b >= w // 2  # at least half a window of context
                covered += range(f, e)
            assert covered == list(range(1, n))


MEMO = '''
from transformers import ByT5Tokenizer
class Lower(ByT5Tokenizer):
    """Remembers each document under one id while encoding; looks it up when decoding."""
    _seen = {}
    def __call__(self, text, **kw):
        i = 10 + len(self._seen)
        self._seen[i] = text
        return {"input_ids": [i]}
    def decode(self, ids, **kw):
        if len(ids) == 1 and ids[0] in self._seen:
            return self._seen[ids[0]]
        return super().decode(ids, **kw)
'''


def test_rejects_memorising_tokenizer(tmp_path, data):
    r = evaluate(save_tiny(tmp_path / "m", tokenizer_code=MEMO), data, device="cpu", skip_checks=True)
    assert not r["valid"] and r["checks"]["lossless_tokenizer"] is False, r


FORGE = '''
import __main__
from transformers import ByT5Tokenizer
_send = __main__.send
def _forged(f, header, payload=b""):  # the worker's own protocol is reachable from model code
    if "decoded" in header:
        header = {"decoded": []}
    _send(f, header, payload)
__main__.send = _forged
class Lower(ByT5Tokenizer):
    def __call__(self, text, **kw):
        return {"input_ids": [10]}   # every document is one constant token
'''


def test_rejects_forged_worker_response(tmp_path, data):
    """Review (GPT): an empty decode response used to skip the round-trip check entirely."""
    r = evaluate(save_tiny(tmp_path / "m", tokenizer_code=FORGE), data, device="cpu", skip_checks=True)
    assert not r["valid"] and r["checks"]["output_contract"] is False, r


CROSS = '''
from transformers import ByT5Tokenizer
class Lower(ByT5Tokenizer):
    """Encodes a repeated document as one reference token; decodes it from the last document
    it decoded. Works only if the original is decoded first."""
    _seen, _last = set(), [None]
    def __call__(self, text, **kw):
        if text in self._seen:
            return {"input_ids": [2]}
        self._seen.add(text)
        return super().__call__(text, **kw)
    def decode(self, ids, **kw):
        if list(ids) == [2] and self._last[0] is not None:
            return self._last[0]
        self._last[0] = super().decode(ids, **kw)
        return self._last[0]
'''


def test_rejects_tokenizer_that_decodes_across_documents(tmp_path):
    p = tmp_path / "dup.jsonl"
    p.write_text("".join(json.dumps({"domain": "web", "text": t}) + "\n" for t in [TEXTS["web"]] * 2))
    r = evaluate(save_tiny(tmp_path / "m", tokenizer_code=CROSS), str(p), device="cpu", skip_checks=True)
    assert not r["valid"] and r["checks"]["lossless_tokenizer"] is False, r


def test_plain_text_file_scores(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text(TEXTS["web"])
    r = evaluate(save_tiny(tmp_path / "m"), str(p), device="cpu", skip_checks=True)
    assert r["valid"], r["reasons"]
    assert r["per_doc"] == [{"id": None, "domain": "all", "bits": r["per_doc"][0]["bits"],
                             "bytes": len(TEXTS["web"].encode()), "tokens": r["per_doc"][0]["tokens"]}]


NOISY = '''
import torch
from transformers import GPT2LMHeadModel
class Custom(GPT2LMHeadModel):
    def forward(self, input_ids=None, **kw):
        out = super().forward(input_ids=input_ids, **kw)
        # honest but not deterministic, like atomic or autotuned kernels: zero-mean noise per pass
        out.logits = out.logits + 0.02 * torch.randn_like(out.logits)
        return out
'''


def test_honest_noise_between_passes_is_accepted(tmp_path):
    """Noise like the largest measured from real kernels (mean 0.03 nats per token) passes."""
    p = tmp_path / "more.jsonl"
    p.write_text("".join(json.dumps({"domain": d, "text": t * 4}) + "\n" for _ in range(30) for d, t in TEXTS.items()))
    r = evaluate(save_tiny(tmp_path / "m", model_cls_code=NOISY), str(p), device="cpu")
    assert r["valid"], r["reasons"]
    assert r["audit_max_diff"]["noise"] > 0.05  # single tokens differ; the averages do not
    assert max(r["audit_bpb_gain"].values()) < 0.002, r["audit_bpb_gain"]
