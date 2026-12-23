#!/usr/bin/env python3
"""EXP-015 gate evaluation (docs/experiments/EXP-015.md). GPU for BPB, CPU for generation.

  python scripts/eval_exp015.py --arm-a A/checkpoints/checkpoint_latest.pt \
      --arm-b B/checkpoints/checkpoint_latest.pt --teacher <exp010 checkpoint_latest.pt> \
      --data fineweb_shards --tokenizer shnu_bpe.json --out exp015_eval.json

BPB uses the method of scripts/eval_exp010.py: the first N non-overlapping (block+1)-token windows,
summed CE in nats over every target token, divided by the UTF-8 bytes of those targets. WikiText-103
validation text is fetched from the Hub (or read from --wikitext-file), tokenized as one stream, and
its sha256 is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import shnu_llm as S  # noqa: E402
from eval_exp010 import fineweb_bpb, generation, load_any, token_byte_lengths  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp015.json")))


def wikitext_text(path: str | None) -> str:
    if path:
        return open(path, encoding="utf-8").read()
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    return "".join(ds["text"])


@torch.no_grad()
def stream_bpb(m, cfg, ids: np.ndarray, tok_bytes: np.ndarray, windows: int, device: str) -> dict:
    T = cfg.block_size
    n = min(windows, len(ids) // (T + 1))
    if n < 1:
        raise SystemExit("text too short for one window")
    nats, nbytes, ntok = 0.0, 0, 0
    for k in range(n):
        w = torch.from_numpy(ids[k * (T + 1):(k + 1) * (T + 1)].astype(np.int64)).unsqueeze(0).to(device)
        logits = m(w[:, :-1])[0].float()
        nats += F.cross_entropy(logits.view(-1, logits.size(-1)), w[:, 1:].reshape(-1), reduction="sum").item()
        tgt = w[0, 1:].cpu().numpy()
        nbytes += int(tok_bytes[tgt].sum())
        ntok += tgt.size
    return {"windows": n, "tokens": ntok, "bytes": nbytes, "mean_ce_nats": round(nats / ntok, 6),
            "bpb": round(nats / math.log(2) / nbytes, 6)}


def integrity(ck: dict) -> dict:
    log = ck.get("log", {})
    losses = [v for k in ("train_loss", "val_loss") for v in log.get(k, [])]
    scales = log.get("loss_scale", [])
    return {"step": ck.get("step"), "max_steps": EXP["train"]["max_steps"], "version": ck.get("config", {}).get("version"),
            "losses_finite": bool(losses) and all(math.isfinite(v) for v in losses),
            "loss_scales_ok": bool(scales) and all(math.isfinite(s) and s > 0 for s in scales)}


def verdict(out: dict) -> dict:
    g, A, B = EXP["gates"], out["A"], out["B"]
    ok = lambda r, arm: (r["integrity"]["step"] == r["integrity"]["max_steps"] and r["integrity"]["losses_finite"]
                         and r["integrity"]["loss_scales_ok"] and r["integrity"]["version"] == f"exp015-{arm}")
    v = {"G0": ok(A, "A") and ok(B, "B"),
         "G1": B["fineweb_val"]["bpb"] <= A["fineweb_val"]["bpb"] - g["G1_margin"],
         "G2": B["wikitext_val"]["bpb"] <= A["wikitext_val"]["bpb"]}
    if "mean_repeated_ngram_frac" in A:
        v["G3"] = B["mean_repeated_ngram_frac"] <= A["mean_repeated_ngram_frac"] + g["G3_margin"]
        v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3"))
    return v


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a", required=True)
    ap.add_argument("--arm-b", required=True)
    ap.add_argument("--teacher")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wikitext-file")
    ap.add_argument("--windows", type=int, default=EXP["eval"]["fineweb_val_windows"])
    ap.add_argument("--wt-windows", type=int, default=EXP["eval"]["wikitext_windows"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-generation", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    tok = S.load_tokenizer(a.tokenizer)
    tb = token_byte_lengths(tok)
    text = wikitext_text(a.wikitext_file)
    wt_ids = np.asarray(tok.encode(text).ids, dtype=np.int64)
    out = {"experiment": "EXP-015", "windows": a.windows, "wt_windows": a.wt_windows,
           "wikitext": {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "tokens": int(wt_ids.size)}}
    runs = [("A", a.arm_a), ("B", a.arm_b)] + ([("teacher", a.teacher)] if a.teacher else [])
    for name, path in runs:
        cfg, m, ck = load_any(path)
        m.to(a.device)
        r = {"fineweb_val": fineweb_bpb(m, cfg, a.data, tb, a.windows, a.device),
             "wikitext_val": stream_bpb(m, cfg, wt_ids, tb, a.wt_windows, a.device)}
        m.to("cpu")
        if name != "teacher":
            r["integrity"] = integrity(ck)
            if not a.skip_generation:
                r.update(generation(m, cfg, tok, spec))
        out[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if not k.startswith("samples")}), flush=True)
    out["verdict"] = verdict(out)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out["verdict"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
