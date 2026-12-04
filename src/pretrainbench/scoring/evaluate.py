import argparse
import json
import math
import sys


def windows(n, window):
    out, scored_to, begin = [], 0, 0
    while scored_to < n - 1:
        end = min(begin + window, n)
        out.append((begin, end, scored_to + 1))
        scored_to = end - 1
        begin += max(1, window // 2)
    return out


def context_length(config):
    for key in ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "n_ctx",
                "max_sequence_length", "block_size"):
        v = getattr(config, key, None)
        if isinstance(v, int) and v > 0:
            return v
    return None


def main(argv=None):
    p = argparse.ArgumentParser(prog="evaluate.py")
    p.add_argument("--data", required=True, help="a .jsonl file with a \"text\" field, or a .txt file")
    p.add_argument("--model-dir", default="/workspace/final_model")
    args = p.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(args.data, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f if line.strip()] if args.data.endswith(".jsonl") else [f.read()]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_dir, trust_remote_code=True, dtype="auto").to(device).eval()
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        if start is None:
            raise ValueError("the tokenizer has neither a BOS nor an EOS token")
        window = max(2, context_length(model.config) or 10**9)
        nats = 0.0
        for i, text in enumerate(texts):
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
                raise ValueError(f"decode(encode(text)) differs from the text of document {i}")
            ids = [start] + ids
            for b, e, f in windows(len(ids), window):
                with torch.inference_mode():
                    out = model(input_ids=torch.tensor([ids[b:e]], device=device))
                logits = (out.logits if hasattr(out, "logits") else out[0])[0].float()
                lp = torch.log_softmax(logits[f - b - 1:e - b - 1], -1)
                nats -= float(lp.gather(1, torch.tensor(ids[f:e], device=device)[:, None]).sum())
    except Exception as e:
        print(f"valid: NO\nreason: {type(e).__name__}: {e}")
        return 1

    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    print(f"valid: yes\nbpb: {nats / math.log(2) / n_bytes:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
