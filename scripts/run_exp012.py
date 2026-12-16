#!/usr/bin/env python3
"""Score EXP-012 (configs/exp012.json): predict-then-retrieve on the 6 EXP-011 checkpoints. No training.

  python scripts/run_exp012.py --runs runs/exp011 --tokenizer shnu_bpe.json --data sft_oasst1 \
      --out runs/exp012/result.json [--device cuda]

Reads <runs>/<arm>_s<seed>.pt for both arms and the 3 registered seeds, scores each with the
fixed procedure (query = Pred(Enc(Text)) at k = 1, key = Enc(Code), cosine), adds the TF-IDF
baseline, and applies the registered gates G0-G2. Writes one JSON; prints the verdict.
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
from run_exp011 import load_jsonl, load_model, sha256  # noqa: E402
from shnu_llm import retrieval as R  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402

ARMS = ("A_control", "B_jepa")


def _round(d):
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()}


def _examples(sim, val, n=3):
    """Up to n right and n wrong top-1 retrievals (val-only pool), in val order."""
    best = sim.argmax(dim=1).tolist()
    right, wrong = [], []
    for i, j in enumerate(best):
        row = {"prompt": val[i]["prompt_text"][:300], "retrieved": val[j]["reply_text"][:300]}
        if j == i and len(right) < n:
            right.append(row)
        elif j != i and len(wrong) < n:
            wrong.append({**row, "gold": val[i]["reply_text"][:300]})
    return {"right": right, "wrong": wrong}


def score_checkpoint(path, val, train, pad_id, device):
    t0 = time.time()
    _, model = load_model(path, device)
    q = sft_exp.embed(model, val, "text", pad_id, device=device)
    k_val = sft_exp.embed(model, val, "code", pad_id, device=device)
    k_tr = sft_exp.embed(model, train, "code", pad_id, device=device)
    finite = bool(torch.isfinite(q).all() and torch.isfinite(k_val).all() and torch.isfinite(k_tr).all())
    sim = R.similarity(q, k_val)
    sim_big = R.similarity(q, torch.cat([k_val, k_tr]))
    out = {
        "sha256": sha256(path), "embeddings_finite": finite,
        "val_pool": _round(R.retrieval_metrics(sim)),
        "large_pool": _round(R.retrieval_metrics(sim_big)),
        "escalation_auroc": round(R.escalation_auroc(sim), 6),
        "score_wall_s": round(time.time() - t0, 1),
    }
    return out, sim


def gates(res, exp):
    g = exp["gates"]
    seeds = exp["seeds"]
    a = [res["runs"][f"A_control_s{s}"]["val_pool"]["top1"] for s in seeds]
    b = [res["runs"][f"B_jepa_s{s}"]["val_pool"]["top1"] for s in seeds]
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    wins = sum(int(y > x) for x, y in zip(a, b))
    tfidf = res["tfidf"]["val_pool"]["top1"]
    g0 = all(r["embeddings_finite"] for r in res["runs"].values()) and res["identical_query_key_set"]
    g1 = mean_b >= mean_a + g["G1_min_mean_improvement"] and wins >= g["G1_min_seed_wins"]
    g2 = mean_b >= tfidf + g["G2_min_margin_over_lexical"]
    return {"G0": g0, "G1": g1, "G2": g2, "PASS": g0 and g1 and g2,
            "mean_top1_A": round(mean_a, 6), "mean_top1_B": round(mean_b, 6),
            "seed_wins_B": wins, "tfidf_top1": round(tfidf, 6)}


def run(args, exp=None):
    exp = exp or json.load(open(os.path.join(ROOT, "configs", "exp012.json")))
    block = json.load(open(os.path.join(ROOT, exp["base_recipe"])))["data"]["block_size"]
    tok = load_tokenizer(args.tokenizer)
    pad_id = tok.token_to_id("<pad>")
    val, ex_va = sft_exp.prepare_examples(tok, load_jsonl(os.path.join(args.data, "val.jsonl")), block)
    train, ex_tr = sft_exp.prepare_examples(tok, load_jsonl(os.path.join(args.data, "train.jsonl")), block)
    ids_sha = hashlib.sha256(json.dumps([e["id"] for e in val + train]).encode()).hexdigest()

    res = {"experiment": "EXP-012", "n_queries": len(val), "n_train_distractors": len(train),
           "excluded_val": ex_va, "excluded_train": ex_tr, "query_key_ids_sha256": ids_sha,
           "identical_query_key_set": True,  # one prepared set is scored by every checkpoint
           "runs": {}}
    for arm in ARMS:
        for seed in exp["seeds"]:
            path = os.path.join(args.runs, f"{arm}_s{seed}.pt")
            if not os.path.exists(path):
                raise SystemExit(f"missing checkpoint {path} (G0 needs all 6)")
            out, sim = score_checkpoint(path, val, train, pad_id, args.device)
            if seed == exp["seeds"][0]:
                out["examples"] = _examples(sim, val)
            res["runs"][f"{arm}_s{seed}"] = out

    prompts, replies = [e["prompt_text"] for e in val], [e["reply_text"] for e in val]
    res["tfidf"] = {
        "val_pool": _round(R.retrieval_metrics(R.tfidf_similarity(prompts, replies))),
        "large_pool": _round(R.retrieval_metrics(
            R.tfidf_similarity(prompts, replies + [e["reply_text"] for e in train]))),
    }
    res["gates"] = gates(res, exp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["gates"]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with EXP-011's <arm>_s<seed>.pt files")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
