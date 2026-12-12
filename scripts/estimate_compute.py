#!/usr/bin/env python3
"""Compute estimate for scaling plans (ESTIMATE, not measurement; throughput ∝ 1/params)."""
from __future__ import annotations

import argparse
import json

BASE_PARAMS = 33_890_816           # v0.2.0 (docs/FINAL_REPORT.md)
BASE_TOK_S = {"owner_brief": 8731.8, "pilot": 9940.6}   # docs/TRAINING_PLAN.md, ROADMAP Phase 3
KAGGLE_GPU_H_PER_WEEK = 30          # approximate; may change



def estimate(params: int, tokens: float, base_tok_s: float, base_params: int = BASE_PARAMS) -> dict:
    tok_s = base_tok_s * base_params / params
    hours = tokens / tok_s / 3600
    return {"params": params, "tokens": tokens, "tokens_per_s": round(tok_s, 1),
            "t4_hours": round(hours, 1), "weeks_of_free_quota": round(hours / KAGGLE_GPU_H_PER_WEEK, 2)}


CANDIDATES = [  # (name, params, tokens)  — params are nominal targets, tokens ≈ 20/param
    ("65M_20tpp", 65_000_000, 1.3e9),
    ("125M_20tpp", 125_000_000, 2.5e9),
    ("125M_5tpp", 125_000_000, 0.625e9),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = []
    for name, p, t in CANDIDATES:
        for src, v in BASE_TOK_S.items():
            rows.append({"candidate": name, "base_throughput": src, **estimate(p, t, v)})
    if a.json:
        print(json.dumps(rows, indent=1))
    else:
        for r in rows:
            print(f"{r['candidate']:12s} {r['base_throughput']:11s} {r['tokens_per_s']:8.1f} tok/s "
                  f"{r['t4_hours']:7.1f} T4-h {r['weeks_of_free_quota']:5.2f} wk")


if __name__ == "__main__":
    main()
