#!/usr/bin/env python3
"""EXP-021: Gatekeeper (docs/experiments/EXP-021.md). No training.

Measures whether SHNU GPT's own confidence tells which tool requests it answers correctly, on the
EXP-016 val split and on BFCL v4 (simple_python, multiple, irrelevance).

  python scripts/run_exp021.py --sft-ckpt exp016_sft.pt --tokenizer shnu_bpe.json --sft sft_exp016 \
      --bfcl gorilla/berkeley-function-call-leaderboard/bfcl_eval/data --out runs/exp021 [--device cuda]
  ... --smoke   # any checkpoint, no version / val-set / BFCL hash checks, for tests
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import gatekeeper as GK  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.sft import render_prompt  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402
from run_exp016 import _greedy, first_turn, load_jsonl, sha256  # noqa: E402
from run_exp018 import load_sft  # noqa: E402  (same subject and version tag as EXP-018)

EXP = json.load(open(os.path.join(ROOT, "configs", "exp021.json")))
CATS = {"simple_python": ("BFCL_v4_simple_python.json", "possible_answer/BFCL_v4_simple_python.json"),
        "multiple": ("BFCL_v4_multiple.json", "possible_answer/BFCL_v4_multiple.json"),
        "irrelevance": ("BFCL_v4_irrelevance.json", None)}


def bfcl_cases(d: str, smoke: bool):
    files_ok, cases = True, []
    for cat, (qf, af) in CATS.items():
        for f in (qf, af):
            if f and not smoke:
                files_ok &= hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest() == EXP["data"]["bfcl"]["files"][f]
        rows = load_jsonl(os.path.join(d, qf))
        ans = {r["id"]: r for r in load_jsonl(os.path.join(d, af))} if af else {}
        for r in rows:
            c = GK.bfcl_case(r, ans.get(r["id"]), cat)
            if c is not None:
                cases.append(c)
    return cases, files_ok


def glaive_cases(val):
    out = []
    for c in val:
        if c["source"] != "glaive" or not c["messages"] or c["messages"][0]["role"] != "system":
            continue
        for want in (True, False):
            r = first_turn(c["messages"], want)
            if r:
                out.append({"id": c["id"], "category": "glaive_call" if want else "glaive_no_call",
                            "messages": r[0], "reference": r[1]})
    return out


def judge(case: dict, text: str) -> bool:
    cat = case["category"]
    if cat in ("glaive_no_call", "irrelevance"):
        return not TC.is_call(text)
    p = TC.parse_call(text)
    if cat == "glaive_call":
        return p is not None and p == TC.parse_call(case["reference"])
    return GK.ast_match(p, case["answer"])


@torch.no_grad()
def run_cases(model, tok, cases, device, block):
    dec = {"route_penalty": EXP["decoding"]["route_penalty"]}
    n_new = EXP["decoding"]["tool_max_new_tokens"]
    bos = tok.token_to_id("<bos>")
    probe = TC.probe_len(tok)
    done, skipped = [], {}
    for c in cases:
        prompt = [bos] + tok.encode(render_prompt(c["messages"])).ids
        if len(prompt) + n_new > block:
            skipped[c["category"]] = skipped.get(c["category"], 0) + 1
            continue
        out, _ = _greedy(model, tok, c["messages"], n_new, device, dec)
        text = tok.decode(out)
        call = TC.is_call(text)
        probs = GK.score_reply(model, prompt, out, GK.decision_span(out, call, probe), device)
        done.append({"id": c["id"], "category": c["category"], "is_call": call, "correct": judge(c, text),
                     "scores": GK.span_scores(probs), "reply": text[:300]})
    return done, skipped


def curves(rows, kind):
    s = [r["scores"][kind] for r in rows]
    ok = [r["correct"] for r in rows]
    out = {}
    for p in (0.90, 0.95, 0.98):
        tau = GK.choose_threshold(s, ok, p, 1)
        out[str(p)] = GK.coverage_precision(s, ok, tau) if tau is not None else {"coverage": 0.0}
    return out


def accuracy(rows):
    by = {}
    for r in rows:
        b = by.setdefault(r["category"], [0, 0])
        b[0] += r["correct"]
        b[1] += 1
    return {k: {"n": n, "accuracy": round(c / n, 6)} for k, (c, n) in by.items()}


def run(a) -> dict:
    conf, g = EXP["confidence"], EXP["gates"]
    tok = load_tokenizer(a.tokenizer)
    before = sha256(a.sft_ckpt)
    cfg, model = load_sft(a.sft_ckpt, a.smoke)
    model.to(a.device).eval()
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    stats_p = os.path.join(a.sft, "stats.json")
    vstats = json.load(open(stats_p))["val"] if os.path.exists(stats_p) else {}
    val_ok = a.smoke or (vstats.get("n") == 2283 and vstats.get("tokens") == 834357)
    bfcl, bfcl_ok = bfcl_cases(a.bfcl, a.smoke)
    gl = glaive_cases(val)
    if a.limit:
        gl, bfcl = gl[:a.limit], bfcl[:a.limit]
    t0 = time.time()
    gl_rows, gl_skip = run_cases(model, tok, gl, a.device, cfg.block_size)
    bf_rows, bf_skip = run_cases(model, tok, bfcl, a.device, cfg.block_size)
    cal = [r for r in gl_rows if GK.is_calibration(r["id"])]
    test = [r for r in gl_rows if not GK.is_calibration(r["id"])]
    kind, tau, cal_info = GK.pick_score(cal, conf["target_precision"], conf["min_kept"])
    if kind is None:
        g1 = g2 = None
    else:
        g1 = GK.coverage_precision([r["scores"][kind] for r in test], [r["correct"] for r in test], tau)
        g2 = GK.coverage_precision([r["scores"][kind] for r in bf_rows], [r["correct"] for r in bf_rows], tau)
        g2["by_category"] = {c: GK.coverage_precision([r["scores"][kind] for r in bf_rows if r["category"] == c],
                                                      [r["correct"] for r in bf_rows if r["category"] == c], tau)
                             for c in CATS}
    after = sha256(a.sft_ckpt)
    v = {"G0": bool(val_ok and bfcl_ok and before == after),
         "G1": bool(g1 and g1["precision"] is not None and g1["precision"] >= g["G1_precision_min"]
                    and g1["coverage"] >= g["G1_coverage_min"]),
         "G2": bool(g2 and g2["kept"] >= g["G2_min_kept"] and g2["precision"] is not None
                    and g2["precision"] >= g["G2_precision_min"])}
    v["PASS"] = v["G0"] and v["G1"] and v["G2"]
    r = {"experiment": "EXP-021", "subject": {"path": a.sft_ckpt, "sha256_before": before, "sha256_after": after},
         "val_set": vstats, "val_set_ok": val_ok, "bfcl_files_ok": bfcl_ok,
         "skipped": {"in_distribution": gl_skip, "bfcl": bf_skip},
         "accuracy_no_threshold": {"in_distribution": accuracy(gl_rows), "bfcl": accuracy(bf_rows)},
         "calibration": {"n": len(cal), "per_kind": cal_info, "selected_kind": kind, "tau": tau},
         "G1_test": g1, "G2_bfcl": g2,
         "curves": {k: {"in_distribution_test": curves(test, k), "bfcl": curves(bf_rows, k)}
                    for k in conf["kinds"]},
         "wall_s": round(time.time() - t0, 1), "verdict": v}
    os.makedirs(a.out, exist_ok=True)
    json.dump(r, open(os.path.join(a.out, "exp021_result.json"), "w"), indent=1)
    with open(os.path.join(a.out, "exp021_cases.jsonl"), "w") as f:
        for row in gl_rows + bf_rows:
            f.write(json.dumps(row) + "\n")
    print("ACCURACY", json.dumps(r["accuracy_no_threshold"]), flush=True)
    print("CALIBRATION", json.dumps(r["calibration"]), flush=True)
    print("VERDICT", json.dumps(v), json.dumps({"G1_test": g1, "G2_bfcl": g2}), flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--bfcl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0, help="cap cases per source (smoke tests only)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if a.limit and not a.smoke:
        raise SystemExit("--limit is for --smoke runs only")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
