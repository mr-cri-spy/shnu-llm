#!/usr/bin/env python3
"""Tokenize a corpus into resumable on-disk shards (format ``shnu-shards/1``).

CPU only. This is the data step for the Phase-3 scale run: the output directory is
read by ``shnu_llm.shards.ShardedDataset`` through memory maps, so training RAM does
not grow with the corpus. See docs/DATA_PIPELINE.md.

Sources (pick one):
  --jsonl FILE [FILE ...]     one JSON object per line, text in --text-field
  --txt FILE [FILE ...]       one document per line
  --hf-dataset NAME           Hugging Face dataset read in streaming mode; needs
                              --hf-revision (a pinned commit) so reruns see the same
                              documents in the same order

Examples:
  python scripts/tokenize_shards.py --tokenizer tokenizer/shnu_bpe.json \\
      --jsonl data/sample.jsonl --out shards/sample --shard-tokens 1000000

  python scripts/tokenize_shards.py --tokenizer tokenizer/shnu_bpe.json \\
      --hf-dataset HuggingFaceFW/fineweb-edu --hf-config sample-10BT --hf-split train \\
      --hf-revision <commit sha> --max-train-tokens 2500000000 --out shards/fineweb_edu_2p5b

Rerunning the same command after an interruption resumes where the last checkpoint
stopped and produces byte-identical shards. A finished directory is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from shnu_llm.data import clean_text  # noqa: E402  (same normalization as v0.2)
from shnu_llm.shards import (  # noqa: E402
    DEFAULT_SPLIT_SALT, ShardError, sha256_path, verify_shards, write_shards,
)


def iter_jsonl(paths, field):
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if field not in obj or not isinstance(obj[field], str):
                    raise SystemExit(f"{p}:{n}: no string field {field!r}")
                yield obj[field]


def iter_txt(paths):
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")


def iter_hf(name, config, split, revision, field):
    from datasets import load_dataset  # optional dependency, only for this source
    ds = load_dataset(name, config, split=split, revision=revision, streaming=True)
    for row in ds:
        yield row[field]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True, help="trained tokenizers JSON file")
    ap.add_argument("--out", required=True, help="output shard directory (dedicated to this run)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", nargs="+")
    src.add_argument("--txt", nargs="+")
    src.add_argument("--hf-dataset")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--hf-config", default=None)
    ap.add_argument("--hf-split", default="train")
    ap.add_argument("--hf-revision", default=None)
    ap.add_argument("--eos-token", default="<eos>")
    ap.add_argument("--shard-tokens", type=int, default=100_000_000)
    ap.add_argument("--val-permille", type=int, default=5,
                    help="validation share in thousandths of documents (default 5 = 0.5%%)")
    ap.add_argument("--split-salt", default=DEFAULT_SPLIT_SALT)
    ap.add_argument("--max-train-tokens", type=int, default=None,
                    help="stop after the document that brings train tokens to this cap")
    ap.add_argument("--min-chars", type=int, default=64,
                    help="skip documents shorter than this after cleaning (v0.2 default 64)")
    ap.add_argument("--checkpoint-every-docs", type=int, default=10_000)
    ap.add_argument("--no-verify", action="store_true", help="skip the final sha256 check")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    eos_id = tok.token_to_id(args.eos_token)
    if eos_id is None:
        raise SystemExit(f"tokenizer has no {args.eos_token!r} token")

    if args.hf_dataset:
        if not args.hf_revision:
            raise SystemExit("--hf-dataset needs --hf-revision (a pinned commit) for reproducible shards")
        source = {"kind": "huggingface", "dataset": args.hf_dataset, "config": args.hf_config,
                  "split": args.hf_split, "revision": args.hf_revision, "field": args.text_field}
        raw = iter_hf(args.hf_dataset, args.hf_config, args.hf_split, args.hf_revision,
                      args.text_field)
    elif args.jsonl:
        source = {"kind": "jsonl", "field": args.text_field,
                  "files": [{"name": os.path.basename(p), "sha256": sha256_path(p)} for p in args.jsonl]}
        raw = iter_jsonl(args.jsonl, args.text_field)
    else:
        source = {"kind": "txt",
                  "files": [{"name": os.path.basename(p), "sha256": sha256_path(p)} for p in args.txt]}
        raw = iter_txt(args.txt)

    docs = (clean_text(t) for t in raw)
    t0 = time.time()

    def progress(n_docs, tokens):
        dt = max(time.time() - t0, 1e-9)
        total = tokens["train"] + tokens["val"]
        print(f"[shards] docs {n_docs:,} | train {tokens['train']:,} | val {tokens['val']:,} "
              f"| {total / dt:,.0f} tok/s", flush=True)

    try:
        man = write_shards(
            docs, lambda t: tok.encode(t).ids, args.out,
            tokenizer_sha256=sha256_path(args.tokenizer), vocab_size=tok.get_vocab_size(),
            eos_id=eos_id, shard_tokens=args.shard_tokens, val_permille=args.val_permille,
            split_salt=args.split_salt, max_train_tokens=args.max_train_tokens,
            min_chars=args.min_chars, source=source,
            checkpoint_every_docs=args.checkpoint_every_docs, progress=progress)
    except ShardError as e:
        raise SystemExit(f"[shards] {e}")
    if not args.no_verify:
        verify_shards(args.out, level="sha256")
    n_shards = len(man["shards"])
    print(f"[shards] done: {n_shards} shards, train {man['tokens']['train']:,} tokens "
          f"({man['docs']['train']:,} docs), val {man['tokens']['val']:,} tokens "
          f"({man['docs']['val']:,} docs), skipped {man['skipped_short']:,} short docs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
