#!/usr/bin/env python3
"""EXP-005 runner (GPU train, CPU eval). Weights never enter git.

  run_exp005.py train --arm control|ul --work W --train T.npy --ckpt C [--device cuda]
  run_exp005.py eval  --work W --val V.npy --ckpt C --tokenizer TOK   (CPU)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
import shnu_llm as S
from shnu_llm.unlikelihood import token_unlikelihood_loss
from run_exp004 import gen_metrics, load_model, sha256

EXP = json.load(open(os.path.join(ROOT, "configs/exp005.json")))


def lr_at(step, ft):
    if step <= ft["warmup_steps"]:
        return ft["lr_peak"] * step / ft["warmup_steps"]
    p = (step - ft["warmup_steps"]) / max(1, ft["steps"] - ft["warmup_steps"])
    return ft["lr_min"] + 0.5 * (ft["lr_peak"] - ft["lr_min"]) * (1 + math.cos(math.pi * p))


def load_stream(path, key):
    assert sha256(path) == EXP["data"][key]["sha256"], f"{key} stream hash mismatch"
    return torch.from_numpy(np.load(path).astype(np.int64))


def train(a):
    ft = EXP["finetune"]; alpha = EXP["arms"][a.arm]["alpha"]
    assert sha256(a.ckpt) == EXP["base_checkpoint"]["sha256"], "base checkpoint hash mismatch"
    torch.manual_seed(ft["seed"])
    data = load_stream(a.train, "train")
    _, m = load_model(a.ckpt); m.to(a.device).train()
    opt = torch.optim.AdamW(m.parameters(), lr=ft["lr_peak"], betas=(0.9, 0.95), weight_decay=0.1)
    g = torch.Generator().manual_seed(ft["seed"])
    B, T = ft["batch_size"], ft["block_size"]
    log, t0 = [], time.time()
    for step in range(1, ft["steps"] + 1):
        for pg in opt.param_groups:
            pg["lr"] = lr_at(step, ft)
        ix = torch.randint(len(data) - T - 1, (B,), generator=g)
        x = torch.stack([data[i:i + T] for i in ix]).to(a.device)
        y = torch.stack([data[i + 1:i + 1 + T] for i in ix]).to(a.device)
        logits, ce = m(x, y)
        ul = token_unlikelihood_loss(logits, x, y) if alpha > 0 else torch.zeros((), device=a.device)
        (ce + alpha * ul).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if step == 1 or step % 50 == 0:
            log.append({"step": step, "lr": round(lr_at(step, ft), 8), "ce": round(ce.item(), 4),
                        "ul": round(ul.item(), 4), "elapsed_s": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    os.makedirs(a.work, exist_ok=True)
    wp = os.path.join(a.work, f"exp005_{a.arm}.pt")
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, wp)
    json.dump({"arm": a.arm, "alpha": alpha, "device": a.device,
               "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
               "weights_sha256": sha256(wp), "log": log, "wall_s": round(time.time() - t0, 1)},
              open(os.path.join(a.work, f"exp005_{a.arm}_trainlog.json"), "w"), indent=2)


@torch.no_grad()
def val_loss(m, val, T=512, n=256):
    m.eval()
    starts = np.linspace(0, len(val) - T - 2, n).astype(int)
    return round(sum(m(val[s:s + T].unsqueeze(0), val[s + 1:s + 1 + T].unsqueeze(0))[1].item()
                     for s in starts) / n, 6)


def evaluate(a):
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    tok = S.load_tokenizer(a.tokenizer); val = load_stream(a.val, "val")
    out = {"weights_sha256": {}}
    for name, path in (("v0.2.0", a.ckpt), ("control", os.path.join(a.work, "exp005_control.pt")),
                       ("ul", os.path.join(a.work, "exp005_ul.pt"))):
        out["weights_sha256"][name] = sha256(path)
        cfg, m = load_model(path)
        n_new = spec.get("max_new_tokens", 80)
        banned, rb = gen_metrics(m, tok, cfg, spec["prompts"], n_new, True)
        allowed, ra = gen_metrics(m, tok, cfg, spec["prompts"], n_new, False)
        out[name] = {"val_loss": val_loss(m, val), "eos_banned": banned, "eos_allowed": allowed,
                     "samples_eos_banned": [r["text"] for r in rb],
                     "samples_eos_allowed": [r["text"] for r in ra]}
        print(name, out[name]["val_loss"], banned, allowed, flush=True)
    b, c, u = out["v0.2.0"], out["control"], out["ul"]
    g0 = abs(b["eos_banned"]["content_word_rep"] - 0.6907) <= 0.0005
    g1 = u["eos_banned"]["content_word_rep"] <= 0.8 * c["eos_banned"]["content_word_rep"]
    g2 = u["val_loss"] <= 1.01 * c["val_loss"]
    g3 = u["val_loss"] <= 1.01 * b["val_loss"]
    out["verdict"] = {"G0": g0, "G1": g1, "G2": g2, "PASS": g0 and g1 and g2, "G3_ship": g3,
                      "G1_limit": round(0.8 * c["eos_banned"]["content_word_rep"], 4),
                      "G2_limit": round(1.01 * c["val_loss"], 6), "G3_limit": round(1.01 * b["val_loss"], 6)}
    print(json.dumps(out["verdict"], indent=1))
    json.dump(out, open(os.path.join(a.work, "exp005_eval.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--arm", choices=["control", "ul"]); ap.add_argument("--work", required=True)
    ap.add_argument("--train"); ap.add_argument("--val"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
