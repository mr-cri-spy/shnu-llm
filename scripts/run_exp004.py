#!/usr/bin/env python3
"""EXP-004 runner. Weights are written to --work (outside the repo), never committed.

  run_exp004.py train --arm control|ul --work W --data D --ckpt C
  run_exp004.py eval  --work W --data D --ckpt C --tokenizer T
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S
from shnu_llm.unlikelihood import token_unlikelihood_loss

EXP = json.load(open(os.path.join(ROOT, "configs/exp004.json")))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stream(data_dir, key):
    f = os.path.join(data_dir, EXP["data"][key]["file"])
    assert sha256(f) == EXP["data"][key]["sha256"], f"{key} stream hash mismatch"
    return torch.from_numpy(np.load(f).astype(np.int64))


def load_model(ckpt):
    cfg = S.ShnuConfig(**json.load(open(os.path.join(ROOT, "configs/v0.2.json"))))
    cfg.vocab_size = 16000
    m = S.ShnuLM(cfg)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"] if "model" in sd else sd)
    return cfg, m


def train(a):
    ft = EXP["finetune"]; alpha = EXP["arms"][a.arm]["alpha"]
    assert sha256(a.ckpt) == EXP["base_checkpoint"]["sha256"]
    torch.manual_seed(ft["seed"])
    data = stream(a.data, "train")
    cfg, m = load_model(a.ckpt); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=ft["lr"], betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(ft["seed"])
    B, T = ft["batch_size"], ft["block_size"]
    log, t0 = [], time.time()
    for step in range(1, ft["steps"] + 1):
        ix = torch.randint(len(data) - T - 1, (B,), generator=g)
        x = torch.stack([data[i:i + T] for i in ix]); y = torch.stack([data[i + 1:i + 1 + T] for i in ix])
        logits, ce = m(x, y)
        ul = token_unlikelihood_loss(logits, x, y) if alpha > 0 else torch.zeros(())
        (ce + alpha * ul).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == 1:
            log.append({"step": step, "ce": round(ce.item(), 4), "ul": round(ul.item(), 4),
                        "elapsed_s": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    os.makedirs(a.work, exist_ok=True)
    torch.save(m.state_dict(), os.path.join(a.work, f"exp004_{a.arm}.pt"))
    json.dump({"arm": a.arm, "alpha": alpha, "log": log, "wall_s": round(time.time() - t0, 1)},
              open(os.path.join(a.work, f"exp004_{a.arm}_trainlog.json"), "w"), indent=2)


@torch.no_grad()
def val_loss(m, val, T=512, n=64):
    m.eval()
    starts = np.linspace(0, len(val) - T - 2, n).astype(int)
    tot = 0.0
    for s in starts:
        x = val[s:s + T].unsqueeze(0); y = val[s + 1:s + 1 + T].unsqueeze(0)
        tot += m(x, y)[1].item()
    return round(tot / n, 6)


@torch.no_grad()
def gen_metrics(m, tok, cfg, prompts, n_new, ban_eos):
    m.eval(); eos = tok.token_to_id("<eos>"); rows = []
    for p in prompts:
        x = torch.tensor([tok.encode(p).ids])
        for _ in range(n_new):
            lg = m(x[:, -cfg.block_size:])[0][:, -1, :]
            if ban_eos:
                lg[:, eos] = -float("inf")
            nxt = lg.argmax(-1, keepdim=True)
            x = torch.cat([x, nxt], 1)
            if not ban_eos and nxt.item() == eos:
                break
        text = tok.decode(x[0].tolist())
        r = S.repetition_metrics(tok.encode(text).ids); r.update(S.content_repetition_metrics(text))
        rows.append({"text": text, **r})
    mean = lambda k: round(sum(r[k] for r in rows) / len(rows), 4)
    return {k: mean(k) for k in ("content_word_rep", "repeated_ngram_frac", "distinct_2", "length")}, rows


def evaluate(a):
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    tok = S.load_tokenizer(a.tokenizer); val = stream(a.data, "val")
    out = {}
    for name, path in (("v0.2.0", a.ckpt), ("control", os.path.join(a.work, "exp004_control.pt")),
                       ("ul", os.path.join(a.work, "exp004_ul.pt"))):
        cfg, m = load_model(path)
        banned, rows_b = gen_metrics(m, tok, cfg, spec["prompts"], spec.get("max_new_tokens", 80), True)
        normal, rows_n = gen_metrics(m, tok, cfg, spec["prompts"], spec.get("max_new_tokens", 80), False)
        out[name] = {"val_loss": val_loss(m, val), "eos_banned": banned, "eos_allowed": normal,
                     "samples_eos_banned": [r["text"] for r in rows_b],
                     "samples_eos_allowed": [r["text"] for r in rows_n]}
        print(name, out[name]["val_loss"], banned, normal, flush=True)
    c, u, b = out["control"], out["ul"], out["v0.2.0"]
    g0 = abs(b["eos_banned"]["content_word_rep"] - 0.6907) <= 0.0005
    g1 = u["eos_banned"]["content_word_rep"] <= 0.8 * c["eos_banned"]["content_word_rep"]
    g2 = u["val_loss"] <= 1.01 * c["val_loss"]
    out["verdict"] = {"G0": g0, "G1": g1, "G2": g2, "PASS": g0 and g1 and g2,
                      "G1_limit": round(0.8 * c["eos_banned"]["content_word_rep"], 4),
                      "G2_limit": round(1.01 * c["val_loss"], 6)}
    print(json.dumps(out["verdict"], indent=1))
    json.dump(out, open(os.path.join(a.work, "exp004_eval.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arm", choices=["control", "ul"])
    ap.add_argument("--work", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tokenizer")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
