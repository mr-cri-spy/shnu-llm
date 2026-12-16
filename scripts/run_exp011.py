#!/usr/bin/env python3
"""Run one EXP-011 arm x seed (configs/exp011.json). GPU; never run before EXP-010 ends.

  python scripts/run_exp011.py --base final.pt --tokenizer shnu_bpe.json --data sft_oasst1 \
      --arm B_jepa --seed 1337 --out runs/exp011 [--device cuda] [--samples 6]

Writes <out>/<arm>_s<seed>.json (metrics, loss log, sha256 of the base, excluded ids) and
<out>/<arm>_s<seed>.pt (fine-tuned weights + config; for EXP-012; never committed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm.jepa import PRED_TOKEN  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = S.ShnuConfig(**{k: v for k, v in ck["config"].items() if k in S.ShnuConfig.__dataclass_fields__})
    cfg.dropout = 0.0
    m = S.ShnuLM(cfg)
    m.load_state_dict(ck["model"])
    return cfg, m.to(device)


def run(args, exp=None):
    exp = exp or json.load(open(os.path.join(ROOT, "configs", "exp011.json")))
    arm, tr = exp["arms"][args.arm], exp["train"]
    if args.seed not in tr["seeds"]:
        raise SystemExit(f"seed {args.seed} not registered: {tr['seeds']}")
    tok = load_tokenizer(args.tokenizer)
    pad_id, pred_id = tok.token_to_id("<pad>"), tok.token_to_id(PRED_TOKEN)
    base_sha = sha256(args.base)
    cfg, model = load_model(args.base, args.device)
    block = exp["data"]["block_size"]
    train, ex_tr = sft_exp.prepare_examples(tok, load_jsonl(os.path.join(args.data, "train.jsonl")), block)
    val, ex_va = sft_exp.prepare_examples(tok, load_jsonl(os.path.join(args.data, "val.jsonl")), block)
    t0 = time.time()
    log = sft_exp.train_arm(model, train, jepa_lambda=arm["jepa_lambda"], jepa_k=arm["jepa_k"],
                            epochs=tr["epochs"], batch=tr["batch_conversations"], lr=tr["lr"],
                            warmup=tr["warmup_steps"], min_ratio=tr["min_lr_ratio"],
                            weight_decay=tr["weight_decay"], betas=(tr["beta1"], tr["beta2"]),
                            clip=tr["grad_clip"], seed=args.seed, pad_id=pad_id, pred_id=pred_id,
                            device=args.device, fp16=tr["dtype"] == "float16")
    train_s = time.time() - t0
    rep, samples = sft_exp.repetition(model, tok, val, device=args.device, keep=args.samples)
    res = {
        "experiment": "EXP-011", "arm": args.arm, "seed": args.seed, "base_sha256": base_sha,
        "n_train": len(train), "n_val": len(val), "excluded_train": ex_tr, "excluded_val": ex_va,
        "steps": log["steps"], "train_wall_s": round(train_s, 1),
        "all_losses_finite": True,  # train_arm raises otherwise
        "val_loss": round(sft_exp.val_loss(model, val, pad_id, device=args.device), 6),
        "repetition": round(rep, 6),
        "jepa_distance": round(sft_exp.jepa_distance(model, val, pad_id, device=args.device), 6),
        "samples": samples, "log": log,
    }
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"{args.arm}_s{args.seed}")
    torch.save({"model": model.state_dict(), "config": cfg.__dict__, "exp011": {k: res[k] for k in ("arm", "seed", "base_sha256")}},
               stem + ".pt")
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("arm", "seed", "steps", "val_loss", "repetition", "jepa_distance", "train_wall_s")}))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=["A_control", "B_jepa"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--samples", type=int, default=6)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
