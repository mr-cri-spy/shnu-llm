"""EXP-011 SFT loop (CE vs CE + LLM-JEPA) and its evaluation. Also used by EXP-012 for embeddings.

Pure functions over in-memory examples so the whole loop runs on CPU in tests with a tiny model.
The recipe values (lr, steps, seeds, gates) live in ``configs/exp011.json``; this module only
implements them.
"""
from __future__ import annotations

import math
import random
from contextlib import nullcontext
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from . import jepa
from .evaluation import repetition_metrics
from .sft import IGNORE_INDEX, collate, render_prompt, tokenize_conversation

EVAL_K = 1  # predictor tokens for views at evaluation and for the exclusion rule (both arms)


def prepare_examples(tok, conversations: Sequence[Dict], block_size: int):
    """(examples, excluded_ids). A conversation is excluded (from BOTH arms) if its SFT sequence or
    either JEPA view at k = EVAL_K does not fit ``block_size``. The rule does not depend on the arm."""
    out, excluded = [], []
    for c in conversations:
        try:
            inp, lab = tokenize_conversation(tok, c["messages"], block_size)
            text, code = jepa.view_ids(tok, c["messages"], EVAL_K, block_size)
        except ValueError:
            excluded.append(c.get("id"))
            continue
        prompt, reply = jepa.split_views(c["messages"])
        out.append({"id": c.get("id"), "inp": inp, "lab": lab, "text": text, "code": code,
                    "prompt_text": render_prompt(prompt), "reply_text": reply})
    return out, excluded


def lr_at(step: int, total: int, lr: float, warmup: int, min_ratio: float) -> float:
    """Linear warmup over ``warmup`` steps, then cosine from lr to lr * min_ratio at ``total``."""
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def epoch_orders(n: int, epochs: int, seed: int) -> List[List[int]]:
    """Shuffle order per epoch, seeded only by ``seed`` -> identical across arms."""
    rng = random.Random(seed)
    orders = []
    for _ in range(epochs):
        o = list(range(n))
        rng.shuffle(o)
        orders.append(o)
    return orders


def _views(batch, key, k, pad_id, pred_id, device):
    seqs = []
    for e in batch:
        s = e[key]
        if key == "text":  # stored with EVAL_K predictor tokens; re-cut to this arm's k
            s = s[:len(s) - EVAL_K] + [pred_id] * k
        seqs.append(s)
    x, n = jepa.pad_views(seqs, pad_id)
    return x.to(device), n.to(device)


def train_arm(model, examples, *, jepa_lambda: float, jepa_k: int, epochs: int, batch: int, lr: float,
              warmup: int, min_ratio: float, weight_decay: float, betas, clip: float, seed: int,
              pad_id: int, pred_id: int, device: str = "cpu", fp16: bool = False, accum: int = 1) -> Dict:
    """Train in place. Returns a log with per-step losses; raises on a non-finite loss.

    ``accum`` > 1 (EXP-022) splits each batch of ``batch`` conversations into ``accum`` micro-batches and
    sums their gradients before one optimizer step (each micro-batch loss weighted by its share of the
    batch's target tokens, so the step equals one full-batch token-mean step). JEPA needs accum == 1."""
    if accum < 1 or (accum > 1 and jepa_lambda > 0):
        raise ValueError("accum must be >= 1, and 1 when jepa_lambda > 0")
    torch.manual_seed(seed)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=tuple(betas))
    use_amp = fp16 and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else nullcontext
    per_epoch = math.ceil(len(examples) / batch)
    total = epochs * per_epoch
    log = {"steps": total, "ce": [], "jepa": []}
    model.train()
    step = 0
    for order in epoch_orders(len(examples), epochs, seed):
        for b in range(per_epoch):
            idx = order[b * batch:(b + 1) * batch]
            ex = [examples[i] for i in idx]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, lr, warmup, min_ratio)
            opt.zero_grad(set_to_none=True)
            if accum == 1:
                x, y = collate([(e["inp"], e["lab"]) for e in ex], pad_id)
                x, y = x.to(device), y.to(device)
                with ctx():
                    _, ce = model(x, y)
                    loss = ce
                    jl = torch.zeros((), device=device)
                    if jepa_lambda > 0:
                        tx, tn = _views(ex, "text", jepa_k, pad_id, pred_id, device)
                        cx, cn = _views(ex, "code", 0, pad_id, pred_id, device)
                        jl = jepa.jepa_loss(model, tx, tn, cx, cn)
                        loss = ce + jepa_lambda * jl
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                scaler.scale(loss).backward()
            else:
                jl = torch.zeros((), device=device)
                n_tgt = sum(sum(t != IGNORE_INDEX for t in e["lab"]) for e in ex)
                ce_sum = 0.0
                size = math.ceil(len(ex) / accum)
                for mb in (ex[i:i + size] for i in range(0, len(ex), size)):
                    x, y = collate([(e["inp"], e["lab"]) for e in mb], pad_id)
                    x, y = x.to(device), y.to(device)
                    share = (y != IGNORE_INDEX).sum().item() / max(1, n_tgt)
                    with ctx():
                        _, mce = model(x, y)
                    if not torch.isfinite(mce):
                        raise FloatingPointError(f"non-finite loss at step {step}")
                    scaler.scale(mce * share).backward()
                    ce_sum += mce.item() * share
                ce = torch.tensor(ce_sum)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            log["ce"].append(round(ce.item(), 6))
            log["jepa"].append(round(jl.item(), 6))
            step += 1
    model.eval()
    return log


@torch.no_grad()
def val_loss(model, examples, pad_id: int, batch: int = 16, device: str = "cpu") -> float:
    """Token-weighted mean cross-entropy over assistant-target tokens."""
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(examples), batch):
        x, y = collate([(e["inp"], e["lab"]) for e in examples[i:i + batch]], pad_id)
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        tot += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                               ignore_index=IGNORE_INDEX, reduction="sum").item()
        n += (y != IGNORE_INDEX).sum().item()
    return tot / max(1, n)


@torch.no_grad()
def embed(model, examples, key: str, pad_id: int, batch: int = 16, device: str = "cpu") -> torch.Tensor:
    """(N, d) float32 last-token embeddings of the ``text`` (with EVAL_K predictor tokens) or ``code`` view."""
    model.eval()
    outs = []
    for i in range(0, len(examples), batch):
        x, n = jepa.pad_views([e[key] for e in examples[i:i + batch]], pad_id)
        outs.append(jepa.last_token_embedding(model, x.to(device), n.to(device)).float().cpu())
    return torch.cat(outs)


def jepa_distance(model, examples, pad_id: int, device: str = "cpu") -> float:
    p = embed(model, examples, "text", pad_id, device=device)
    c = embed(model, examples, "code", pad_id, device=device)
    return (1.0 - F.cosine_similarity(p, c, dim=-1)).mean().item()


@torch.no_grad()
def repetition(model, tok, examples, max_new: int = 80, device: str = "cpu", keep: int = 0):
    """(mean repeated_ngram_frac of greedy replies, first ``keep`` sample replies)."""
    eos = tok.token_to_id("<eos>")
    fracs, samples = [], []
    for e in examples:
        prompt = e["text"][:len(e["text"]) - EVAL_K]  # bos + rendered prompt, no predictor token
        idx = torch.tensor([prompt], device=device)
        out = model.generate(idx, max_new, temperature=0, eos_id=eos, use_cache=True)[0, len(prompt):].tolist()
        if eos in out:
            out = out[:out.index(eos)]
        fracs.append(repetition_metrics(out)["repeated_ngram_frac"])
        if len(samples) < keep:
            samples.append({"id": e["id"], "reply": tok.decode(out)})
    return sum(fracs) / max(1, len(fracs)), samples
