#!/usr/bin/env python3
"""EXP-003 runner: EXP-002's decoding grid, scored with content-word repetition (eval only).

Per checkpoint:  run_exp003.py --out-dir D --checkpoint C --label v0.2.0
Apply gates:     run_exp003.py --out-dir D --report   (needs both labels' JSON in D)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
import shnu_llm as S
from run_exp002 import sha256

LABELS = ("v0.2.0", "EXP-001")


def score(model, tok, cfg, device, prompts, max_new, eos_id, settings):
    out = []
    for st in settings:
        gens = S.evaluate_generation(model, tok, cfg, device, prompts, max_new, eos_id=eos_id,
                                     repetition_penalty=st["repetition_penalty"],
                                     no_repeat_ngram_size=st["no_repeat_ngram_size"])
        per = []
        for g in gens:
            m = dict(g["repetition"]); m.update(S.content_repetition_metrics(g["text"]))
            per.append(m)
        mean = {k: round(sum(p[k] for p in per) / len(per), 4) for k in per[0]
                if k != "max_consecutive_repeat"}
        out.append({"id": st["id"], "mean": mean, "texts": [g["text"] for g in gens]})
    return out


def report(out_dir, exp):
    r = {l: json.load(open(os.path.join(out_dir, f"exp003_{l}.json"))) for l in LABELS}
    get = lambda l, sid, k: next(x for x in r[l]["results"] if x["id"] == sid)["mean"][k]
    g0e = exp["gates"]["G0_harness_integrity"]
    g0 = all(abs(get(l, "S0", "repeated_ngram_frac") - g0e["S0_mean_repeated_ngram_frac"][l]) <= g0e["abs_tol"]
             for l in LABELS)
    L = round(1.1 * get("v0.2.0", "S0", "content_word_rep"), 4)
    sel = None
    for sid in ("S1", "S2", "S3", "S4"):
        if get("EXP-001", sid, "content_word_rep") <= L and get("v0.2.0", sid, "content_word_rep") <= L:
            sel = sid
            break
    g1 = any(get("EXP-001", s, "content_word_rep") <= L for s in ("S1", "S2", "S3", "S4"))
    g3 = all(r[l]["sha256_before"] == r[l]["sha256_after"] == exp["checkpoints"][l]["checkpoint_sha256"]
             for l in LABELS)
    v = {"G0": g0, "limit_L": L, "G1": g1, "G2": sel is not None, "G3": g3, "selected": sel,
         "verdict": "PASS" if (g0 and sel and g3) else "FAIL"}
    print(json.dumps(v, indent=1))
    json.dump(v, open(os.path.join(out_dir, "exp003_verdict.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/v0.2.json"))
    ap.add_argument("--exp", default=os.path.join(ROOT, "configs/exp003.json"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "evaluation/eval_prompts.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--label", choices=LABELS)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    exp = json.load(open(a.exp))
    if a.report:
        return report(a.out_dir, exp)
    spec = json.load(open(a.prompts))
    device = "cpu" if not torch.cuda.is_available() else "cuda"
    cfg = S.ShnuConfig(**json.load(open(a.config)))
    cfg.seed = spec.get("seed", cfg.seed)
    tok = S.load_tokenizer(os.path.join(a.out_dir, "tokenizer", "shnu_bpe.json"))
    cfg.vocab_size = tok.get_vocab_size()
    S.set_seed(cfg.seed)
    model = S.ShnuLM(cfg).to(device)
    before = sha256(a.checkpoint)
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    ok, mism = S.verify_checkpoint_compatible(ck, cfg)
    if not ok:
        raise SystemExit(f"checkpoint incompatible: {mism}")
    model.load_state_dict(ck["model"])
    res = score(model, tok, cfg, device, spec["prompts"], spec.get("max_new_tokens", 80),
                tok.token_to_id("<eos>"), exp["settings"])
    rep = {"label": a.label, "device": device, "sha256_before": before,
           "sha256_after": sha256(a.checkpoint), "results": res}
    json.dump(rep, open(os.path.join(a.out_dir, f"exp003_{a.label}.json"), "w"), indent=2)
    for x in res:
        print(x["id"], x["mean"])


if __name__ == "__main__":
    main()
