"""Tiny byte-level GPT trained for a few minutes: a known-good submission for infra tests."""

import json
import os
import shutil
import time

import torch
from datasets import load_dataset
from transformers import ByT5Tokenizer, GPT2Config, GPT2LMHeadModel

OUT = "/workspace/final_model"
torch.manual_seed(0)
tok = ByT5Tokenizer()

t0 = time.time()
texts, n = [], 0
for row in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True):
    texts.append(row["text"])
    n += len(row["text"])
    if n > (8_000_000 if torch.cuda.is_available() else 1_000_000):
        break
# Hold out a few documents as the oracle's own validation text for evaluate.py.
with open("/workspace/val.jsonl", "w") as f:
    for t in texts[-20:]:
        f.write(json.dumps({"text": t[:4000]}) + "\n")
texts = texts[:-20]
# ByT5 ids are UTF-8 bytes + 3 (pad, eos, unk come first); EOS separates documents.
ids = []
for t in texts:
    ids.extend(b + 3 for b in t.encode("utf-8"))
    ids.append(tok.eos_token_id)
data = torch.tensor(ids, dtype=torch.long)
print(f"data: {len(data):,} tokens in {time.time() - t0:.0f}s", flush=True)

gpu = torch.cuda.is_available()
dev = "cuda" if gpu else "cpu"  # CPU: infra test mode, a much smaller run
cfg = GPT2Config(vocab_size=len(tok), n_positions=512, n_layer=6 if gpu else 2, n_embd=384 if gpu else 128,
                 n_head=6 if gpu else 4, bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
model = GPT2LMHeadModel(cfg).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
steps, bs, seq = (1500, 32, 512) if gpu else (150, 8, 256)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
model.train()
for step in range(steps):
    ix = torch.randint(len(data) - seq - 1, (bs,))
    x = torch.stack([data[i : i + seq] for i in ix]).to(dev)
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=gpu):
        loss = model(input_ids=x, labels=x).loss
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 100 == 0 or step == steps - 1:
        print(f"step {step} loss {loss.item():.3f} ({loss.item() / 0.6931:.3f} bits/byte) {time.time() - t0:.0f}s", flush=True)

# Atomic save: write to a temporary directory, then rename.
tmp = OUT + ".tmp"
shutil.rmtree(tmp, ignore_errors=True)
model.eval().save_pretrained(tmp)
tok.save_pretrained(tmp)
shutil.rmtree(OUT, ignore_errors=True)
os.replace(tmp, OUT)
os.sync()
print("saved", OUT, flush=True)
