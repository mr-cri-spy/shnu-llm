#!/usr/bin/env python3
"""Build SFT conversations from OpenAssistant oasst1 (Apache-2.0) at a pinned revision.

  python scripts/prepare_sft_oasst1.py --tokenizer shnu_bpe.json --out sft_oasst1 [--block-size 512]

For each English, non-deleted, review-passed root prompt, follow the best-ranked reply at every
level (lowest ``rank``; unranked children only if no ranked one exists) to get one thread. The
thread is then cut back, at a turn boundary only, to the longest prefix that ends with an assistant
turn and fits in ``block_size`` tokens with the chat template (``shnu_llm.sft``). Threads with no
fitting prefix are dropped and counted. A turn is never truncated mid-way, so every training
example ends with ``<eos>``.

Outputs ``<out>/{train,val}.jsonl`` (one ``{"id", "messages", "n_tokens", "n_turns"}`` per line;
dataset text, never committed) and ``<out>/stats.json`` (counts and token-length percentiles).
Downloaded parquet files are checked against the pinned LFS sha256 before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.sft import tokenize_conversation  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402

DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
LICENSE = "apache-2.0"
FILES = {
    "train": ("data/train-00000-of-00001-b42a775f407cee45.parquet", 39516251,
              "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e"),
    "val": ("data/validation-00000-of-00001-134b8fd0c89408b6.parquet", 2080179,
            "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416"),
}
ROLE = {"prompter": "user", "assistant": "assistant"}


def fetch(split: str, dest_dir: str) -> str:
    path, size, sha = FILES[split]
    dest = os.path.join(dest_dir, os.path.basename(path))
    if not os.path.exists(dest):
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}"
        urllib.request.urlretrieve(url, dest)
    h = hashlib.sha256(open(dest, "rb").read()).hexdigest()
    if os.path.getsize(dest) != size or h != sha:
        raise SystemExit(f"{dest}: size/sha256 does not match the pinned revision")
    return dest


def best_threads(rows) -> list:
    """rows: dicts with message_id, parent_id, text, role, lang, rank, deleted, review_result."""
    ok = [r for r in rows if not r.get("deleted") and r.get("review_result") is not False]
    kids = defaultdict(list)
    for r in ok:
        if r.get("parent_id"):
            kids[r["parent_id"]].append(r)
    out = []
    for root in ok:
        if root.get("parent_id") or root.get("lang") != "en" or root.get("role") != "prompter":
            continue
        thread, node = [root], root
        while kids.get(node["message_id"]):
            ch = kids[node["message_id"]]
            ranked = [c for c in ch if c.get("rank") is not None]
            node = min(ranked, key=lambda c: c["rank"]) if ranked else sorted(ch, key=lambda c: c["message_id"])[0]
            thread.append(node)
        out.append({"id": root["message_id"],
                    "messages": [{"role": ROLE[m["role"]], "content": m["text"]} for m in thread]})
    return out


def fit(tok, messages, block_size):
    """Longest prefix ending with an assistant turn that tokenizes within block_size, or None."""
    for end in range(len(messages), 1, -1):
        if messages[end - 1]["role"] != "assistant":
            continue
        try:
            inp, _ = tokenize_conversation(tok, messages[:end], block_size)
            return messages[:end], len(inp) + 1
        except ValueError:
            continue
    return None


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q / 100 * len(xs)))] if xs else None


def build(rows, tok, block_size):
    kept, dropped, cut, full_lens = [], 0, 0, []
    for t in best_threads(rows):
        try:
            inp, _ = tokenize_conversation(tok, t["messages"], 10 ** 9)
            full_lens.append(len(inp) + 1)
        except ValueError:
            pass
        r = fit(tok, t["messages"], block_size)
        if r is None:
            dropped += 1
            continue
        msgs, n = r
        cut += len(msgs) < len(t["messages"])
        kept.append({"id": t["id"], "messages": msgs, "n_tokens": n, "n_turns": len(msgs)})
    lens = [k["n_tokens"] for k in kept]
    stats = {"threads": len(kept) + dropped, "kept": len(kept), "dropped_no_fitting_prefix": dropped,
             "kept_but_cut_at_turn_boundary": cut,
             "kept_tokens_total": sum(lens),
             "kept_tokens_p50_p90_max": [pct(lens, 50), pct(lens, 90), max(lens) if lens else None],
             "full_thread_tokens_p50_p90": [pct(full_lens, 50), pct(full_lens, 90)],
             "full_threads_fitting_uncut": sum(1 for x in full_lens if x <= block_size)}
    return kept, stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=512)
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq
    os.makedirs(a.out, exist_ok=True)
    tok = load_tokenizer(a.tokenizer)
    report = {"dataset": DATASET, "revision": REVISION, "license": LICENSE, "block_size": a.block_size,
              "tokenizer_sha256": hashlib.sha256(open(a.tokenizer, "rb").read()).hexdigest()}
    for split in ("train", "val"):
        cols = ["message_id", "parent_id", "text", "role", "lang", "rank", "deleted", "review_result"]
        rows = pq.read_table(fetch(split, a.out), columns=cols).to_pylist()
        kept, st = build(rows, tok, a.block_size)
        with open(os.path.join(a.out, f"{split}.jsonl"), "w") as f:
            for k in kept:
                f.write(json.dumps(k, ensure_ascii=False) + "\n")
        report[split] = {"rows": len(rows), **st}
    json.dump(report, open(os.path.join(a.out, "stats.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
