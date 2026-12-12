#!/usr/bin/env python3
"""EXP-006 runner (registration: docs/experiments/EXP-006.md, gates unchanged).

  train: reuses the EXP-005 training loop verbatim with configs/exp006.json (seed 2026, CE only).
  eval:  CPU, the same library calls evaluation/evaluate.py makes (seed 1337, eval_iters 100,
         train+val PackedDataset), plus BPB and the EOS-banned content_word_rep probe.

  run_exp006.py train --work W --train T.npy --ckpt C --device cuda
  run_exp006.py eval  --work W --train T.npy --val V.npy --ckpt C --tokenizer TOK
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
import shnu_llm as S
import run_exp005 as R5
from run_exp004 import gen_metrics, load_model, sha256

EXP = json.load(open(os.path.join(ROOT, "configs/exp006.json")))


def train(a):
    R5.EXP = EXP                                # same loop, EXP-006 recipe (seed 2026)
    R5.train(SimpleNamespace(arm="candidate", work=a.work, train=a.train, ckpt=a.ckpt, device=a.device))
    for ext in (".pt", "_trainlog.json"):
        os.replace(os.path.join(a.work, f"exp005_candidate{ext}"), os.path.join(a.work, f"exp006_candidate{ext}"))


def harness(path, tok, tr, va, spec):
    """Mirror of evaluation/evaluate.py for one checkpoint (CPU)."""
    cfg = S.ShnuConfig(**json.load(open(os.path.join(ROOT, "configs/v0.2.json"))))
    cfg.seed = spec.get("seed", cfg.seed); cfg.vocab_size = tok.get_vocab_size()
    datasets = {"train": S.PackedDataset(tr, cfg.block_size, "cpu"), "val": S.PackedDataset(va, cfg.block_size, "cpu")}
    S.set_seed(cfg.seed)
    _, m = load_model(path)
    ppl = S.validation_perplexity(m, datasets, cfg, "cpu", spec.get("eval_iters", 100))
    gens = S.evaluate_generation(m, tok, cfg, "cpu", spec["prompts"], spec.get("max_new_tokens", 80),
                                 eos_id=tok.token_to_id("<eos>"))
    rep = round(sum(g["repetition"]["repeated_ngram_frac"] for g in gens) / len(gens), 4)
    banned, rows = gen_metrics(m, tok, cfg, spec["prompts"], spec.get("max_new_tokens", 80), True)
    return {"perplexity": ppl, "mean_repeated_ngram_frac": rep, "eos_banned": banned,
            "samples_harness": [g["text"] for g in gens], "samples_eos_banned": [r["text"] for r in rows]}


def evaluate(a):
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    tok = S.load_tokenizer(a.tokenizer)
    for key, p in (("train", a.train), ("val", a.val)):
        assert sha256(p) == EXP["data"][key]["sha256"], f"{key} hash mismatch"
    tr, va = np.load(a.train), np.load(a.val)
    n_bytes = len(tok.decode(va.tolist()).encode("utf-8"))     # same byte counting as the v0.2.0 BPB run
    tpb = len(va) / n_bytes
    out = {"val_tokens": int(len(va)), "val_utf8_bytes": n_bytes, "tokens_per_byte": tpb, "weights_sha256": {}}
    for name, path in (("v0.2.0", a.ckpt), ("candidate", os.path.join(a.work, "exp006_candidate.pt"))):
        t0 = time.time()
        out["weights_sha256"][name] = sha256(path)
        r = harness(path, tok, tr, va, spec)
        r["bpb"] = round(r["perplexity"]["val_loss"] * tpb / math.log(2), 6)
        r["eval_wall_s"] = round(time.time() - t0, 1)
        out[name] = r
        print(name, r["perplexity"], "BPB", r["bpb"], "rep", r["mean_repeated_ngram_frac"], "eos-banned", r["eos_banned"], flush=True)
    b, c, n = out["v0.2.0"], out["candidate"], EXP["gates"]["numeric"]
    g0 = (abs(b["bpb"] - 1.040343) <= 1e-4 and abs(b["mean_repeated_ngram_frac"] - 0.0963) <= 0.0005
          and abs(b["eos_banned"]["content_word_rep"] - 0.6907) <= 0.0005)
    g1 = c["bpb"] <= n["bpb_max"]
    g2 = c["mean_repeated_ngram_frac"] <= n["repetition_max"]
    g3 = c["eos_banned"]["content_word_rep"] <= n["eosbanned_max"]
    out["verdict"] = {"G0": g0, "G1": g1, "G2": g2, "G3": g3, "PASS": all((g0, g1, g2, g3))}
    print(json.dumps(out["verdict"], indent=1))
    json.dump(out, open(os.path.join(a.work, "exp006_eval.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--work", required=True); ap.add_argument("--train", required=True)
    ap.add_argument("--val"); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer"); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
