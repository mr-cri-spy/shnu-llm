#!/usr/bin/env python3
"""EXP-032: LoRA fine-tune of the EXP-031 open model (docs/experiments/EXP-032.md). Trains a LoRA adapter on a
hash-ordered sample of the EXP-030 train mix, rendered in the model's own chat template (assistant turns are
the targets), merges it, and runs the EXP-031 gate eval on the same cases.

  SHNU_EXP_CONFIG=configs/exp030.json python scripts/run_exp032.py --sft <sft_exp030 dir> --bfcl <bfcl data> \
      --out runs/exp032 [--device cuda] [--limit N --smoke]

Output: <out>/exp032_result.json, <out>/exp032_cases.jsonl and <out>/adapter/exp032_lora.pt (the LoRA A and B
matrices, small; shnu_llm.lora, no peft).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import lora as LO  # noqa: E402
from shnu_llm import open_model as OM  # noqa: E402
import run_exp031 as R31  # noqa: E402
from run_exp016 import load_jsonl  # noqa: E402

# EXP-033 and later reuse this runner with their own config (SHNU_OPEN_CONFIG); output names follow its id.
EXP = json.load(open(os.path.join(ROOT, os.environ.get("SHNU_OPEN_CONFIG", "configs/exp032.json"))))
EID = EXP["experiment"]["id"].lower().replace("-", "")
R31.EXP = EXP          # the eval reads its settings and gates from this config


def hkey(cid: str) -> str:
    return hashlib.blake2b(cid.encode("utf-8"), digest_size=8).hexdigest()


def sample(rows, n: int):
    """The first ``n`` rows in hash order of their ids (deterministic, source mix kept on average)."""
    return sorted(rows, key=lambda r: hkey(r["id"]))[:n]


def batches(exs, batch: int, seed: int):
    """Length-grouped batches in a seeded random order."""
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]["inp"]))
    bs = [order[i:i + batch] for i in range(0, len(order), batch)]
    random.Random(seed).shuffle(bs)
    return bs


def collate(exs, idx, pad_id, device):
    L = max(len(exs[i]["inp"]) for i in idx)
    inp = torch.full((len(idx), L), pad_id, dtype=torch.long)
    lab = torch.full((len(idx), L), -100, dtype=torch.long)
    att = torch.zeros((len(idx), L), dtype=torch.long)
    for j, i in enumerate(idx):
        n = len(exs[i]["inp"])
        inp[j, :n] = torch.tensor(exs[i]["inp"])
        lab[j, :n] = torch.tensor(exs[i]["lab"])
        att[j, :n] = 1
    return inp.to(device), lab.to(device), att.to(device)


def lr_at(step, total, base, warmup, min_ratio):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def train(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tr = EXP["train"]
    repo = a.model or EXP["model"]["repo"]
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    rows = load_jsonl(os.path.join(a.sft, "train.jsonl"))
    rows = sample(rows, a.limit or tr["conversations"])
    exs, dropped = [], 0
    by_src = {}
    for r in rows:
        ex = OM.train_example(tok, r["messages"], tr["max_len"])
        if ex is None:
            dropped += 1
            continue
        exs.append(ex)
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"train examples {len(exs)} (dropped {dropped}) by source {json.dumps(by_src)}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(repo).to(a.device)        # float32 master weights
    if a.device.startswith("cuda"):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lc = EXP["lora"]
    wrapped = LO.apply_lora(model, lc["target_modules"], lc["r"], lc["alpha"], lc["dropout"])
    params = LO.lora_parameters(model)
    print(f"LoRA on {len(wrapped)} layers, {sum(p.numel() for p in params):,} trainable parameters", flush=True)
    opt = torch.optim.AdamW(params, lr=tr["lr"], betas=(tr["beta1"], tr["beta2"]), weight_decay=tr["weight_decay"])
    fp16 = a.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    bs = batches(exs, tr["batch"], tr["seed"])
    total = math.ceil(len(bs) / tr["accum"])
    model.train()
    losses, step, t0 = [], 0, time.time()
    pad = tok.pad_token_id
    for k, idx in enumerate(bs):
        inp, lab, att = collate(exs, idx, pad, a.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            loss = model(input_ids=inp, attention_mask=att, labels=lab).loss / tr["accum"]
        if not torch.isfinite(loss):
            raise SystemExit(f"loss not finite at batch {k}")
        scaler.scale(loss).backward()
        losses.append(loss.item() * tr["accum"])
        if (k + 1) % tr["accum"] == 0 or k == len(bs) - 1:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, tr["lr"], tr["warmup_steps"], tr["min_lr_ratio"])
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, tr["grad_clip"])
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{total} loss {sum(losses[-50 * tr['accum']:]) / len(losses[-50 * tr['accum']:]):.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "adapter"), exist_ok=True)
    torch.save({"lora": LO.lora_state_dict(model), "config": lc, "base": repo},
               os.path.join(a.out, "adapter", f"{EID}_lora.pt"))
    model = LO.merge_lora(model).eval()
    if a.device.startswith("cuda"):
        model = model.half()
    log = {"examples": len(exs), "dropped": dropped, "by_source": by_src, "steps_planned": total, "steps_done": step,
           "all_losses_finite": all(math.isfinite(x) for x in losses), "train_wall_s": round(time.time() - t0, 1),
           "loss_every_50": losses[::50 * tr["accum"]]}
    return tok, model, repo, log


def run(a):
    tok, model, repo, log = train(a)
    rev = None
    if not a.smoke:
        try:
            from huggingface_hub import model_info
            rev = model_info(repo).sha
        except Exception as e:
            print("revision lookup failed:", e, flush=True)
    r = R31.evaluate(model, tok, {"repo": repo, "revision": rev, "license": EXP["model"]["license"],
                                  "adapter": os.path.join(a.out, "adapter")}, a, eid=EID, extra={"train": log})
    if not (log["steps_done"] == log["steps_planned"] > 0 and log["all_losses_finite"]):
        r["verdict"]["G0"] = r["verdict"]["PASS"] = False
        json.dump(r, open(os.path.join(a.out, f"{EID}_result.json"), "w"), indent=1)
        print("VERDICT", json.dumps(r["verdict"]), flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="the EXP-030 data build (train.jsonl, val.jsonl)")
    ap.add_argument("--bfcl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="override the registered repo (smoke tests only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if (a.limit or a.model) and not a.smoke:
        raise SystemExit("--limit and --model are for --smoke runs only")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
