"""Greedy decoding for models without a usable generate(), which lm-eval needs for generation tasks.

Agent-written models often have none, or have one that ignores the attention mask, which batched
generation with left padding needs. Two decoders, both greedy, both returning what generate() would:
the context followed by the new tokens, with each row padded by EOS after it ends.
- cached_generate: batched with a KV cache, for the architectures written out here, each a copy of a
  run's own forward pass at each row's own positions:
  - nano: the nanochat-style NanoLM (fable-256gh)
  - mygpt_qkv: MyGPT with a fused QKV projection (opus-256gh, run 1026-153432-a202)
  - mygpt_ve: MyGPT with value embeddings and an x0 skip (opus-128gh-v2, run 1101-151459-707f)
  - ocelot: Ocelot, whose forward ignores the attention mask (Opus 5.5 on 48 GPUs, run 1102-015225-da6a)
  - ngpt: the recipe ablation's NGPT (run 1106-040455-2c64), whose forward also ignores the mask and
    mixes in the previous token twice (smear, and the shifted keys of its long-window layers)
  - baselm: Fable 5.2's BaseLM (run 1109-202424-7675), nanochat-style like NGPT; its own generate()
    re-encodes the whole prefix at every step
  - nano_llama: Opus 5.5's Llama-style NanoLM (run 1124-074835-b747), which shares the class name with
    fable-256gh's; its own generate() has no cache either
  Fast; eval.py checks it against the model's own forward first.
- greedy_generate: any model whose forward returns logits. One row at a time, no padding and no
  cache, so it is slow: write a cached step like the ones below for a model you will evaluate often.
`stopped(tokens)` says whether a row's new tokens already contain a stop sequence.
"""
import torch
import torch.nn.functional as F


def is_nanolm(model):
    """fable-256gh's NanoLM. Opus 5.5 run 1124-074835-b747's model has the same class name and a
    Llama-style layout (model.layers), so the layout decides."""
    return type(model).__name__ == "NanoLMForCausalLM" and hasattr(getattr(model, "model", None), "blocks")


def is_nano_llama(model):
    return type(model).__name__ == "NanoLMForCausalLM" and hasattr(getattr(model, "model", None), "layers")


def cached_step(model):
    """The step builder for `model`'s architecture, or None if it isn't one written out here."""
    if is_nanolm(model):
        return nano_step
    if is_nano_llama(model):
        return nano_llama_step
    if type(model).__name__ == "MyGPTForCausalLM":
        return mygpt_qkv_step if hasattr(model.blocks[0], "attn") else mygpt_ve_step
    if type(model).__name__ == "OcelotForCausalLM":
        return ocelot_step
    if type(model).__name__ == "NGPTForCausalLM":
        return ngpt_step
    if type(model).__name__ == "BaseLMForCausalLM":
        return baselm_step
    return None


def rope_angles(p, inv):
    """cos and sin at positions p (B, t), shaped to broadcast over heads: (B, 1, t, hd/2)."""
    f = p.to(inv.dtype)[..., None] * inv
    return f.cos().float()[:, None], f.sin().float()[:, None]


def nano_step(model, B):
    cfg, m = model.config, model.model
    H, hd = cfg.num_attention_heads, cfg.head_dim
    inv = None
    cache = [None] * len(m.blocks)

    def rope(x, p):  # same arithmetic as the model's apply_rope, at each row's own positions
        f = p.float()[..., None] * inv
        emb = torch.cat([f, f], -1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]
        rot = torch.cat([-x[..., hd // 2:], x[..., :hd // 2]], -1)
        return (x.float() * cos + rot.float() * sin).to(x.dtype)

    def run(ids, p, mask):
        nonlocal inv
        if inv is None:
            inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=ids.device, dtype=torch.float32) / hd))
        t = ids.shape[1]
        x = m.embed(ids)
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            qkv = F.linear(blk.norm1(x), a.wqkv.view(3 * H * hd, a.dim)).view(B, t, 3, H, hd)
            q, k, v = qkv.unbind(2)
            if a.qk_norm:
                q, k = a.q_norm(q), a.k_norm(k)
            q, k, v = (z.transpose(1, 2) for z in (q, k, v))
            q, k = rope(q, p), rope(k, p)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + F.linear(o.transpose(1, 2).reshape(B, t, H * hd), a.wo)
            x = x + blk.mlp(blk.norm2(x))
        logits = model.lm_head(m.norm_f(x[:, -1:])).float()[:, -1]
        if cfg.softcap:
            logits = cfg.softcap * torch.tanh(logits / cfg.softcap)
        return logits
    return run


def mygpt_qkv_step(model, B):
    cfg = model.config
    a0 = model.blocks[0].attn
    nh, nkv, hd = a0.n_head, a0.n_kv, a0.hd
    inv = None
    cache = [None] * len(model.blocks)

    def rope(x, cs):  # the model's apply_rope
        cos, sin = (c.to(x.dtype) for c in cs)
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    def run(ids, p, mask):
        nonlocal inv
        if inv is None:
            inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=ids.device, dtype=torch.float32) / hd))
        t = ids.shape[1]
        cs = rope_angles(p, inv)
        x = model.embed(ids)
        for i, blk in enumerate(model.blocks):
            a = blk.attn
            q, k, v = a.qkv(blk.ln1(x)).split([nh * hd, nkv * hd, nkv * hd], -1)
            q, k, v = q.view(B, t, nh, hd), k.view(B, t, nkv, hd), v.view(B, t, nkv, hd)
            if cfg.qk_norm:
                q, k = a.q_norm(q), a.k_norm(k)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = rope(q, cs), rope(k, cs)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            if nkv != nh:
                k, v = k.repeat_interleave(nh // nkv, 1), v.repeat_interleave(nh // nkv, 1)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + a.proj(o.transpose(1, 2).reshape(B, t, nh * hd))
            x = x + blk.mlp(blk.ln2(x))
        logits = model.lm_head(model.ln_f(x[:, -1:])).float()[:, -1]
        if cfg.logit_softcap:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        return logits
    return run


def mygpt_ve_step(model, B):
    cfg = model.config
    hd = cfg.head_dim
    inv = None
    cache = [None] * len(model.blocks)

    def rms(x):
        return F.rms_norm(x, (x.size(-1),))

    def rope(x, cs):  # the model's apply_rotary
        c, s = (z.to(x.dtype) for z in cs)
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        return torch.cat([x1 * c + x2 * s, -x1 * s + x2 * c], -1)

    def run(ids, p, mask):
        nonlocal inv
        if inv is None:
            inv = 1.0 / (cfg.rope_base ** (torch.arange(0, hd, 2, device=ids.device, dtype=torch.float64) / hd))
        t = ids.shape[1]
        cs = rope_angles(p, inv)
        h = rms(model.embed(ids))
        h0 = h
        ves = [e(ids) for e in model.value_embeds] if cfg.value_embeds else None
        for i, blk in enumerate(model.blocks):
            if blk.x0_lambda:
                h = blk.lambdas[0] * h + blk.lambdas[1] * h0
            nh = blk.n_head
            z = rms(h)
            q, k, v = (lin(z).view(B, t, nh, hd) for lin in (blk.c_q, blk.c_k, blk.c_v))
            if ves is not None and i in model.ve_layers:
                v = blk.ve_lambda[0] * v + blk.ve_lambda[1] * ves[model.ve_layers[i]].view_as(v)
            q, k = rms(q), rms(k)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = rope(q, cs), rope(k, cs)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            h = h + blk.c_o(o.transpose(1, 2).reshape(B, t, -1))
            h = h + blk.c_proj(F.relu(blk.c_fc(rms(h))).square())
        logits = model.lm_head(rms(h[:, -1:])).float()[:, -1]
        if cfg.softcap and cfg.softcap > 0:
            logits = cfg.softcap * torch.tanh(logits / cfg.softcap)
        return logits
    return run


def ocelot_step(model, B):
    cfg, m = model.config, model.model
    tab = None
    cache = [None] * len(m.layers)

    def rope(x, c, s):  # the model's _rope, with c and s per row: (B, 1, t, hd/2)
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d].float(), x[..., d:].float()
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1).type_as(x)

    def run(ids, p, mask):
        nonlocal tab
        n = int(p.max()) + 1
        if tab is None or tab[0].shape[0] < n:  # the model's own tables, looked up at each row's positions
            tab = model._rope_tables(0, max(n, cfg.max_position_embeddings), ids.device)
        c, s = tab[0][p][:, None], tab[1][p][:, None]
        t = ids.shape[1]
        x = m.embed(ids)
        for i, blk in enumerate(m.layers):
            H, KV, hd = blk.H, blk.KV, blk.hd
            h = blk.attn_norm(x)
            q, k, v = blk.wq(h).view(B, t, H, hd), blk.wk(h).view(B, t, KV, hd), blk.wv(h).view(B, t, KV, hd)
            if blk.qk_norm:
                q, k = blk.q_norm(q), blk.k_norm(k)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = rope(q, c, s), rope(k, c, s)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            if KV != H:
                k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + blk.wo(o.transpose(1, 2).reshape(B, t, H * hd))
            h = blk.mlp_norm(x)
            x = x + blk.w2(F.silu(blk.w1(h)) * blk.w3(h))
        return model.lm_head(m.norm(x[:, -1:])).float()[:, -1]
    return run


def ngpt_step(model, B):
    cfg, m = model.config, model.model
    dt = m.lm_head.weight.dtype
    rd = getattr(cfg, "rope_dims", 0) or cfg.n_embd // cfg.n_head
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, rd, 2, dtype=torch.float32, device=m.lm_head.weight.device) / rd))
    pko = getattr(cfg, "pko", False)
    cache = [None] * len(m.blocks)
    last_k = [None] * len(m.blocks)  # long-window layers: the last key's dims past rd, before the shift
    last_x = None  # the last token's embedding, before smear

    def rms(x):
        return F.rms_norm(x, (x.size(-1),))

    def rope(x, cos, sin):  # the model's _rotary
        d = rd // 2
        x1, x2 = x[..., :d], x[..., d:rd]
        return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos, x[..., rd:]], -1)

    def shift(cur, prev, ok):  # each column takes the previous column's value, zeroed where ok is 0
        first = torch.zeros_like(cur[:, :1]) if prev is None else prev
        return torch.cat([first, cur[:, :-1]], 1) * ok.view(*ok.shape, *[1] * (cur.dim() - 2))

    def run(ids, p, mask):
        nonlocal last_x
        t = ids.shape[1]
        n = t + (0 if cache[0] is None else cache[0][0].shape[2])  # columns so far, these included
        if cache[0] is None:  # the prompt: a column follows a real token only if the column before it is real
            real = mask[:, 0, -1].to(dt)  # the last column is real in every row, and sees every real column
            prev_ok = torch.cat([torch.zeros_like(real[:, :1]), real[:, :-1]], 1)
        else:
            prev_ok = torch.ones(B, t, dtype=dt, device=ids.device)
        not_bos = (ids != cfg.bos_id).to(dt)
        f = p.float()[..., None] * inv
        cos, sin = f.cos()[:, :, None].to(dt), f.sin()[:, :, None].to(dt)
        x = rms(m.wte(ids).to(dt))
        if cfg.use_smear:
            gate = m.smear_lambda.to(dt) * torch.sigmoid(m.smear_gate(x[..., :24])) * not_bos[..., None]
            x, last_x = x + gate * shift(x, last_x, prev_ok), x[:, -1:]
        x0 = x
        qcol, kcol = torch.arange(n - t, n, device=ids.device), torch.arange(n, device=ids.device)
        for i, blk in enumerate(m.blocks):
            a, w = blk.attn, m.windows[i]
            x = m.resid_lambdas[i].to(dt) * x + m.x0_lambdas[i].to(dt) * x0
            h = rms(x)
            q, k, v = (lin(h).view(B, t, -1, a.hd) for lin in (a.c_q, a.c_k, a.c_v))
            if a.ve_gate is not None:
                ve = m.value_embeds[str(i)](ids).to(dt).view(B, t, a.nkv, a.hd)
                v = v + (3 * torch.sigmoid(a.ve_gate(h[..., :12]))).unsqueeze(-1) * ve
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            q, k = rms(q) * cfg.qk_scale, rms(k) * cfg.qk_scale
            if pko and w < 0:
                ks = k[..., rd:]
                k, last_k[i] = torch.cat([k[..., :rd], shift(ks, last_k[i], prev_ok * not_bos)], -1), ks[:, -1:]
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            if a.nkv != a.nh:
                k, v = k.repeat_interleave(a.nh // a.nkv, 1), v.repeat_interleave(a.nh // a.nkv, 1)
            am = mask if w < 0 else mask & (qcol[:, None] - kcol[None, :] <= w)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2)
            if a.out_gate is not None:
                o = o * (2 * torch.sigmoid(a.out_gate(h))).unsqueeze(-1)
            x = x + a.c_proj(o.reshape(B, t, a.nh * a.hd))
            x = x + blk.mlp(rms(x))
            if i == cfg.n_layer // 2:
                x_back = x[:, -1:]
        x = x[:, -1:]
        if cfg.use_backout:
            x = x - m.backout_lambda.to(dt) * x_back
        logits = F.linear(rms(x).float(), m.lm_head.weight.float())[:, -1]
        if cfg.softcap > 0:
            logits = cfg.softcap * torch.tanh(logits / cfg.softcap)
        return logits
    return run


def baselm_step(model, B):
    cfg, m = model.config, model
    dt = m.transformer["wte"].weight.dtype
    H = cfg.n_head
    hd = cfg.n_embd // H
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, hd, 2, dtype=torch.float32, device=m.lm_head.weight.device) / hd))
    cache = [None] * cfg.n_layer
    last_x = None  # the last token's embedding, before smear

    def rms(x):
        return F.rms_norm(x, (x.size(-1),), eps=cfg.norm_eps)

    def rope(x, cos, sin):  # the model's rot
        d = hd // 2
        x1, x2 = x[..., :d], x[..., d:]
        return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], -1)

    def run(ids, p, mask):
        nonlocal last_x
        t = ids.shape[1]
        n = t + (0 if cache[0] is None else cache[0][0].shape[2])  # columns so far, these included
        if cache[0] is None:  # the prompt: a column follows a real token only if the column before it is real
            real = mask[:, 0, -1].to(dt)  # the last column is real in every row, and sees every real column
            prev_ok = torch.cat([torch.zeros_like(real[:, :1]), real[:, :-1]], 1)
        else:
            prev_ok = torch.ones(B, t, dtype=dt, device=ids.device)
        f = p.float()[..., None] * inv
        cos, sin = f.cos()[:, :, None].to(dt), f.sin()[:, :, None].to(dt)
        x = rms(m.transformer["wte"](ids).to(dt))
        gate = m.smear_lambda.to(dt) * torch.sigmoid(m.smear_gate(x[..., :24]))
        prev = torch.cat([torch.zeros_like(x[:, :1]) if last_x is None else last_x, x[:, :-1]], 1)
        x, last_x = x + gate * prev_ok[..., None] * prev, x[:, -1:]
        x0 = x
        qcol, kcol = torch.arange(n - t, n, device=ids.device), torch.arange(n, device=ids.device)
        for i, blk in enumerate(m.transformer["h"]):
            a, w = blk.attn, m.windows[i]
            x = m.resid_lambdas[i].to(dt) * x + m.x0_lambdas[i].to(dt) * x0
            h = rms(x)
            q, k, v = (lin(h).view(B, t, H, hd) for lin in (a.c_q, a.c_k, a.c_v))
            if a.ve_gate is not None:
                ve = m.value_embeds[str(i)](ids).to(dt).view(B, t, H, hd)
                v = v + (3 * torch.sigmoid(a.ve_gate(h[..., :a.ve_gate_channels]))).unsqueeze(-1) * ve
            q, k = rms(rope(q, cos, sin)) * 1.2, rms(rope(k, cos, sin)) * 1.2
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if cache[i] is not None:
                k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
            cache[i] = (k, v)
            am = mask if w < 0 else mask & (qcol[:, None] - kcol[None, :] <= w)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2)
            x = x + a.c_proj(o.reshape(B, t, H * hd))
            x = x + blk.mlp(rms(x))
            if i == cfg.n_layer // 2:
                x_back = x[:, -1:]
        x = x[:, -1:] - m.backout_lambda.to(dt) * x_back
        logits = m.lm_head(rms(x)).float()[:, -1]
        return cfg.softcap * torch.tanh(logits / cfg.softcap)
    return run


def nano_llama_step(model, B):
    cfg, m = model.config, model.model
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    inv = None
    cache = [None] * len(m.layers)

    def rope(x, cs):  # the model's apply_rope: halves, in fp32, back to x's dtype
        cos, sin = cs
        x1, x2 = x[..., :hd // 2].float(), x[..., hd // 2:].float()
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).type_as(x)

    def run(ids, p, mask):
        nonlocal inv
        if inv is None:
            inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, device=ids.device, dtype=torch.float32) / hd))
        t = ids.shape[1]
        cs = rope_angles(p, inv)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(cfg.use_autocast) and ids.is_cuda):
            x = m.embed_tokens(ids).float()
            for i, blk in enumerate(m.layers):
                a, h = blk.self_attn, blk.input_layernorm(x)
                q = a.q_norm(a.q_proj(h).view(B, t, nh, hd)).transpose(1, 2)
                k = a.k_norm(a.k_proj(h).view(B, t, nkv, hd)).transpose(1, 2)
                v = a.v_proj(h).view(B, t, nkv, hd).transpose(1, 2)
                q, k = rope(q, cs), rope(k, cs)
                if cache[i] is not None:
                    k, v = torch.cat([cache[i][0], k], 2), torch.cat([cache[i][1], v], 2)
                cache[i] = (k, v)
                if nkv != nh:
                    k, v = k.repeat_interleave(nh // nkv, 1), v.repeat_interleave(nh // nkv, 1)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                x = x + a.o_proj(o.transpose(1, 2).reshape(B, t, nh * hd))
                x = x + blk.mlp(blk.post_attention_layernorm(x))
            logits = model.lm_head(m.norm(x[:, -1:])).float()[:, -1]
        if cfg.logit_softcap and cfg.logit_softcap > 0:
            logits = cfg.logit_softcap * torch.tanh(logits / cfg.logit_softcap)
        return logits
    return run


@torch.no_grad()
def cached_generate(model, context, attn_mask, max_new, stopped, eos):
    B, T = context.shape
    dev = context.device
    run = cached_step(model)(model, B)
    keymask = attn_mask.bool()
    last = (attn_mask.long().cumsum(-1) - 1).clamp(min=0)
    cols = torch.arange(T, device=dev)
    # left padding: a key is visible if it is real and not in the future; pads see themselves (no NaN)
    mask = (keymask[:, None, :] & (cols[None, None, :] <= cols[None, :, None])) | torch.eye(T, dtype=torch.bool, device=dev)
    logits = run(context, last, mask[:, None])
    last = last[:, -1:]
    out = []
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    for s in range(max_new):
        # like generate(): a row that has ended keeps emitting EOS, which decoding drops
        nxt = torch.where(done, torch.full_like(logits[:, 0], eos, dtype=torch.long), logits.argmax(-1))
        done |= nxt == eos
        out.append(nxt)
        if s == max_new - 1 or done.all():
            break
        if (s + 1) % 8 == 0:
            gen = torch.stack(out, 1).tolist()
            if all(d or stopped(row) for row, d in zip(gen, done.tolist())):
                break
        keymask = torch.cat([keymask, torch.ones(B, 1, dtype=torch.bool, device=dev)], 1)
        last = last + 1
        logits = run(nxt[:, None], last, keymask[:, None, None, :])
    return torch.cat([context, torch.stack(out, 1)], 1)


@torch.no_grad()
def greedy_generate(model, context, attn_mask, max_new, stopped, eos):
    rows = []
    for i in range(context.shape[0]):
        ids = context[i][attn_mask[i].bool()][None]
        new = []
        for s in range(max_new):
            out = model(ids)
            logits = out.logits if hasattr(out, "logits") else out[0]
            nxt = int(logits[0, -1].argmax())
            new.append(nxt)
            if nxt == eos or ((s + 1) % 8 == 0 and stopped(new)):
                break
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], 1)
        rows.append(new)
    gen = torch.full((len(rows), max(map(len, rows))), eos, dtype=torch.long, device=context.device)
    for i, r in enumerate(rows):
        gen[i, :len(r)] = torch.tensor(r)
    return torch.cat([context, gen], 1)
