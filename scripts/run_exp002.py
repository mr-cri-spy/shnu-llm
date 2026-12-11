#!/usr/bin/env python3
"""EXP-002 runner: evaluate the fixed decoding grid on one checkpoint (eval only, no training)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_grid(model, tok, cfg, device, prompts, max_new_tokens, eos_id, settings):
    out = []
    for st in settings:
        gens = S.evaluate_generation(model, tok, cfg, device, prompts, max_new_tokens, eos_id=eos_id,
                                     repetition_penalty=st["repetition_penalty"],
                                     no_repeat_ngram_size=st["no_repeat_ngram_size"])
        mean = lambda k: round(sum(g["repetition"][k] for g in gens) / len(gens), 4)
        out.append({"id": st["id"], "mean_repeated_ngram_frac": mean("repeated_ngram_frac"),
                    "mean_distinct_1": mean("distinct_1"), "mean_distinct_2": mean("distinct_2"),
                    "max_consecutive_repeat": max(g["repetition"]["max_consecutive_repeat"] for g in gens),
                    "samples": [g["text"][:300] for g in gens[:3]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/v0.2.json"))
    ap.add_argument("--exp", default=os.path.join(ROOT, "configs/exp002.json"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "evaluation/eval_prompts.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    exp = json.load(open(a.exp))
    spec = json.load(open(a.prompts))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = S.ShnuConfig(**json.load(open(a.config)))
    cfg.seed = spec.get("seed", cfg.seed)
    tok = S.load_tokenizer(os.path.join(a.out_dir, "tokenizer", "shnu_bpe.json"))
    cfg.vocab_size = tok.get_vocab_size()
    S.set_seed(cfg.seed)
    model = S.ShnuLM(cfg).to(device)
    before = after = None
    if a.checkpoint:
        before = sha256(a.checkpoint)
        ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
        ok, mism = S.verify_checkpoint_compatible(ck, cfg)
        if not ok:
            raise SystemExit(f"checkpoint incompatible: {mism}")
        model.load_state_dict(ck["model"])
    res = run_grid(model, tok, cfg, device, spec["prompts"], spec.get("max_new_tokens", 80),
                   tok.token_to_id("<eos>"), exp["settings"])
    if a.checkpoint:
        after = sha256(a.checkpoint)
    rep = {"label": a.label, "checkpoint": a.checkpoint or "random-init (dry run)",
           "sha256_before": before, "sha256_after": after, "results": res}
    p = os.path.join(a.out_dir, f"exp002_{a.label}.json")
    json.dump(rep, open(p, "w"), indent=2)
    for r in res:
        print(r["id"], r["mean_repeated_ngram_frac"], r["mean_distinct_1"])
    print("->", p)


if __name__ == "__main__":
    main()
