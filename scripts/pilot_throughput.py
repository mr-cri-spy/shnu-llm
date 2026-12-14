#!/usr/bin/env python3
"""Roadmap 3.2: measured training-throughput pilot for the scale candidates.

Protocol and decision rule are fixed in docs/experiments/PILOT-3.2.md BEFORE any GPU number exists.
Methodology = `shnu_llm.benchmark.benchmark_throughput` (fresh random model, synthetic batches,
the real optimizer / AMP / grad-accum / grad-clip, nothing read or written except this report),
i.e. the same method behind the documented 9,940.6 tok/s v0.2 pilot.

For each config: keep 64 sequences per optimizer step (v0.2: 16 x 4), try micro-batches
16 -> 8 -> 4 in float16 and keep the first that fits; then re-measure that micro-batch in bfloat16
and float32 (the EXP-006 Kaggle loop ran fp32 at 12,467 tok/s, faster than the documented AMP figures).
The v0.2 (34M) config runs first in the same session as a calibration control.

  GPU (Kaggle T4):  python scripts/pilot_throughput.py --device cuda --out pilot.json
  CPU smoke test:   python scripts/pilot_throughput.py --device cpu --smoke --configs configs/smoke.json --out x.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.benchmark import benchmark_throughput  # noqa: E402
from shnu_llm.checkpoint_safety import expected_param_count  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.utils import env_report  # noqa: E402

CALIBRATION = "configs/v0.2.json"
CANDIDATES = ("configs/scale_70m.json", "configs/scale_125m.json")
SEQS_PER_STEP = 64                    # v0.2.0: batch_size 16 x grad_accum_steps 4
MICRO_BATCHES = (16, 8, 4)
DTYPES = ("float16", "bfloat16", "float32")
TOKENS_PER_PARAM = (5, 10, 20)
FREE_QUOTA_H_PER_WEEK = 30.0          # approximate Kaggle free GPU quota (docs/KAGGLE_SETUP.md)
BUDGET_T4_HOURS = 75.0                # decision-rule budget, fixed in docs/experiments/PILOT-3.2.md
DOC_TPS = {"v0.2 pilot, bf16 (docs/TRAINING_PLAN.md)": 9940.6, "owner brief": 8731.8}


def _is_oom(e: BaseException) -> bool:
    oom_t = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom_t is not None and isinstance(e, oom_t)) or "out of memory" in str(e).lower()


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure_config(path, device, steps, warmup, bench=benchmark_throughput,
                   micro_batches=MICRO_BATCHES, dtypes=DTYPES):
    base = json.load(open(os.path.join(ROOT, path) if not os.path.isabs(path) else path))
    params = expected_param_count(ShnuConfig(**base))
    runs, fitted = [], None

    def one(mb, dt):
        cfg = ShnuConfig(**{**base, "batch_size": mb, "grad_accum_steps": SEQS_PER_STEP // mb, "dtype": dt})
        try:
            r = bench(cfg, device, steps=steps, warmup=warmup, verbose=False)
            return {"micro_batch": mb, "dtype": dt, "oom": False, **r}
        except Exception as e:  # noqa: BLE001 - only OOM is tolerated, everything else re-raises
            if not _is_oom(e):
                raise
            return {"micro_batch": mb, "dtype": dt, "oom": True}
        finally:
            _free()

    for mb in micro_batches:
        r = one(mb, dtypes[0])
        runs.append(r)
        if not r["oom"]:
            fitted = mb
            break
    if fitted is not None:
        for dt in dtypes[1:]:
            runs.append(one(fitted, dt))
    ok = [r for r in runs if not r["oom"] and not r.get("nan_or_inf_detected") and r.get("tokens_per_second")]
    best = max(ok, key=lambda r: r["tokens_per_second"]) if ok else None
    return {"config": path, "params": params, "runs": runs,
            "best": None if best is None else {k: best[k] for k in
                                               ("micro_batch", "dtype", "tokens_per_second", "peak_vram_gb")}}


def projections(params, tps):
    out = []
    for tpp in TOKENS_PER_PARAM:
        tokens = params * tpp
        h = tokens / tps / 3600.0
        out.append({"tokens_per_param": tpp, "tokens": tokens, "t4_hours_lower_bound": round(h, 1),
                    "weeks_of_free_quota": round(h / FREE_QUOTA_H_PER_WEEK, 2)})
    return out


def recommend(rows, budget=BUDGET_T4_HOURS):
    """Pre-registered rule (docs/experiments/PILOT-3.2.md). ``rows``: candidate results (calibration excluded)
    each with ``params`` and ``projections``. R1: largest candidate whose 20 tok/param run fits the budget.
    R2: else largest whose 10 tok/param run fits. R3: else stay at 34M (data-quality track)."""
    measured = [r for r in rows if r.get("projections")]
    for tpp, rule in ((20, "R1"), (10, "R2")):
        fits = [r for r in measured
                if next(p for p in r["projections"] if p["tokens_per_param"] == tpp)["t4_hours_lower_bound"] <= budget]
        if fits:
            top = max(fits, key=lambda r: r["params"])
            return {"rule": rule, "config": top["config"], "tokens_per_param": tpp, "budget_t4_hours": budget}
    return {"rule": "R3", "config": CALIBRATION, "tokens_per_param": None, "budget_t4_hours": budget}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--configs", nargs="*", default=None, help="override (smoke only)")
    ap.add_argument("--smoke", action="store_true", help="allow CPU / custom configs; no recommendation")
    a = ap.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("pilot: no CUDA device; refusing to report CPU numbers as a GPU pilot")
    if not a.smoke and (a.device != "cuda" or a.configs):
        raise SystemExit("pilot: CPU runs and custom config lists are allowed only with --smoke")
    configs = a.configs or [CALIBRATION, *CANDIDATES]
    report = {"protocol": "docs/experiments/PILOT-3.2.md", "smoke": a.smoke,
              "measured_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "env": env_report(a.device), "seqs_per_step": SEQS_PER_STEP,
              "steps": a.steps, "warmup": a.warmup, "results": []}
    if a.device == "cuda":
        report["env"]["bf16_supported_reported"] = bool(torch.cuda.is_bf16_supported())
    for path in configs:
        r = measure_config(path, a.device, a.steps, a.warmup)
        if r["best"]:
            r["projections"] = projections(r["params"], r["best"]["tokens_per_second"])
        report["results"].append(r)
        print(json.dumps({"config": path, "params": r["params"], "best": r["best"]}), flush=True)
        json.dump(report, open(a.out, "w"), indent=2)              # partial results survive a crash
    if not a.smoke:
        cal = next((r for r in report["results"] if r["config"] == CALIBRATION and r["best"]), None)
        if cal:
            report["calibration"] = {k: round(cal["best"]["tokens_per_second"] / v, 3) for k, v in DOC_TPS.items()}
        report["recommendation"] = recommend([r for r in report["results"] if r["config"] != CALIBRATION])
    json.dump(report, open(a.out, "w"), indent=2)
    print("recommendation:", report.get("recommendation"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
