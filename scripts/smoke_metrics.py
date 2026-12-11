#!/usr/bin/env python3
"""Deterministic smoke-model metrics used by the CI eval-regression gate.

SMOKE-SIZE random-init model (seed 1337, ~0.2M params). Says nothing about v0.2.0 quality:
it only detects unintended changes to the model/eval code path.
  python scripts/smoke_metrics.py            # print
  python scripts/smoke_metrics.py --write    # (re)write tests/golden/smoke_eval.json
"""
import json, os, sys
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "tests", "golden", "smoke_eval.json")


def smoke_model():
    S.set_seed(1337)
    cfg = S.ShnuConfig(vocab_size=256, n_layers=2, n_heads=4, d_model=64, block_size=64)
    return S.ShnuLM(cfg).eval(), cfg


def smoke_metrics(model=None, cfg=None):
    if model is None:
        model, cfg = smoke_model()
    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, cfg.vocab_size, (8, 65), generator=g)
    with torch.no_grad():
        logits, _ = model(x[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), x[:, 1:].reshape(-1)).item()
        gen = model.generate(x[:1, :8].clone(), 56, temperature=0.0, use_cache=False)[0].tolist()
    return {"val_loss": round(loss, 5),
            "repeated_ngram_frac": S.repetition_metrics(gen[8:])["repeated_ngram_frac"]}


if __name__ == "__main__":
    m = smoke_metrics()
    print(json.dumps(m, indent=2))
    if "--write" in sys.argv:
        json.dump({"note": "smoke-size random-init model; regression gate only",
                   "tolerance": {"val_loss": 0.01, "repeated_ngram_frac": 0.05}, **m},
                  open(GOLDEN, "w"), indent=2)
