#!/usr/bin/env python3
"""EXP-019 preference pairs from HuggingFaceH4/ultrafeedback_binarized (MIT).

Keeps pairs with score_chosen > score_rejected, the same prompt on both sides, a final assistant reply on
both, and both sides fitting --block-size tokens in the SHNU chat template. Train pairs come from
train_prefs in hash order (up to --train), held-out pairs from test_prefs (up to --test).
Writes uf_train.jsonl, uf_test.jsonl ({id, prompt, chosen, rejected}) and uf_stats.json.

  python scripts/prepare_dpo_exp019.py --tokenizer shnu_bpe.json --out dpo_exp019
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm.dpo import pair_example  # noqa: E402
from prepare_sft_exp016 import fetch_hub, hkey  # noqa: E402

UF = ("HuggingFaceH4/ultrafeedback_binarized", "mit")
FILES = {"train": "data/train_prefs-00000-of-00001.parquet", "test": "data/test_prefs-00000-of-00001.parquet"}


def uf_pair(row: dict):
    """(prompt_messages, chosen, rejected) or None."""
    c, r = row.get("chosen") or [], row.get("rejected") or []
    if len(c) < 2 or len(r) < 2 or c[-1].get("role") != "assistant" or r[-1].get("role") != "assistant":
        return None
    if (row.get("score_chosen") or 0) <= (row.get("score_rejected") or 0):
        return None
    pc = [{"role": m["role"], "content": m["content"]} for m in c[:-1]]
    pr = [{"role": m["role"], "content": m["content"]} for m in r[:-1]]
    if pc != pr or not all(m["role"] in ("system", "user", "assistant") and (m["content"] or "").strip() for m in pc):
        return None
    return pc, c[-1]["content"] or "", r[-1]["content"] or ""


def select(tok, rows, limit, block_size, prefix):
    kept, st = [], {"rows": len(rows), "unusable": 0, "no_fit": 0}
    order = sorted(range(len(rows)), key=lambda i: hkey(f"{prefix}-{rows[i].get('prompt_id', i)}"))
    for i in order:
        if len(kept) >= limit:
            break
        p = uf_pair(rows[i])
        if p is None:
            st["unusable"] += 1
            continue
        try:
            pair_example(tok, p[0], p[1], p[2], block_size)
        except ValueError:
            st["no_fit"] += 1
            continue
        kept.append({"id": f"{prefix}-{rows[i].get('prompt_id', i)}", "prompt": p[0], "chosen": p[1], "rejected": p[2]})
    st["kept"] = len(kept)
    return kept, st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=512)
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--test", type=int, default=300)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    from shnu_llm.tokenizer import load_tokenizer
    os.makedirs(a.out, exist_ok=True)
    tok = load_tokenizer(a.tokenizer)
    stats = {"block_size": a.block_size, "license": UF[1]}
    for sp, limit in (("train", a.train), ("test", a.test)):
        path, meta = fetch_hub(UF[0], FILES[sp], a.out)
        rows = pq.read_table(path, columns=["prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"]).to_pylist()
        kept, st = select(tok, rows, limit, a.block_size, f"uf{sp}")
        with open(os.path.join(a.out, f"uf_{sp}.jsonl"), "w") as f:
            for e in kept:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        stats[sp] = {**st, **meta}
    json.dump(stats, open(os.path.join(a.out, "uf_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
