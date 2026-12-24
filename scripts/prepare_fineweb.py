#!/usr/bin/env python3
"""Download pinned FineWeb-Edu parquet files, tokenize with the SHNU tokenizer, write uint16 shards.

  python scripts/prepare_fineweb.py --config configs/fineweb_prep.json \
      --tokenizer shnu_bpe.json --out /kaggle/working/fineweb_shards --tmp /kaggle/temp/dl

Every downloaded file is checked against the sha256 pinned in the config (the HF LFS oid) before
it is read, then deleted. Processing stops once ``target_train_tokens`` is reached. Writes
``manifest.json`` with per-shard sha256 and a ``meta`` block (source revision, files used, counts,
tokens/byte, timings). Needs pyarrow and tokenizers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import shards as SH  # noqa: E402

HF = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: str, size: int, sha: str, retries: int = 4) -> None:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(dest) == size and sha256_file(dest) == sha:
                return
            print(f"  attempt {attempt}: size/sha mismatch", flush=True)
        except Exception as e:  # network errors: retry with backoff
            print(f"  attempt {attempt}: {type(e).__name__}: {e}", flush=True)
        time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(f"could not download a verified copy of {url}")


def parquet_docs(path: str, batch_rows: int = 2048):
    import pyarrow.parquet as pq
    for rb in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=["id", "text"]):
        d = rb.to_pydict()
        for i, t in zip(d["id"], d["text"]):
            yield {"id": i, "text": t}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--target-train-tokens", type=int, help="override (e.g. a small smoke run)")
    ap.add_argument("--max-files", type=int)
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config))
    target = a.target_train_tokens or cfg["target_train_tokens"]

    if sha256_file(a.tokenizer) != cfg["tokenizer_sha256"]:
        print("tokenizer sha256 does not match the config", file=sys.stderr)
        return 2
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    eos = tok.token_to_id("<eos>")

    def encode_batch(texts):
        return [e.ids for e in tok.encode_batch(texts)]

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.tmp, exist_ok=True)
    writers = {s: SH.ShardWriter(a.out, s, cfg["shard_tokens"]) for s in ("train", "val")}
    used, totals, t0 = [], {"docs": 0, "bytes": 0, "train_docs": 0, "val_docs": 0}, time.time()
    for f in cfg["files"][: a.max_files]:
        if writers["train"].total >= target:
            break
        local = os.path.join(a.tmp, os.path.basename(f["path"]))
        url = HF.format(dataset=cfg["dataset"], revision=cfg["revision"], path=f["path"])
        td = time.time()
        print(f"download {f['path']}", flush=True)
        download(url, local, f["size"], f["sha256"])
        dl_s = time.time() - td
        tt = time.time()
        st = SH.tokenize_documents(parquet_docs(local), encode_batch, eos, writers, cfg["val_per_mille"],
                                   stop_train_tokens=target)
        os.remove(local)
        for k in totals:
            totals[k] += st[k]
        used.append({**f, "docs": st["docs"], "download_s": round(dl_s, 1),
                     "tokenize_s": round(time.time() - tt, 1), "partial": st["stopped_early"]})
        print(json.dumps({"file": f["path"], "train_tokens": writers["train"].total,
                          "val_tokens": writers["val"].total, "elapsed_s": round(time.time() - t0)}), flush=True)

    shards = {s: writers[s].close() for s in writers}
    n_tok = writers["train"].total + writers["val"].total
    meta = {k: cfg[k] for k in ("dataset", "config", "license", "revision", "tokenizer_sha256", "val_per_mille")}
    meta.update({"target_train_tokens": target, "files_used": used, **totals,
                 "train_tokens": writers["train"].total, "val_tokens": writers["val"].total,
                 "tokens_per_byte": round(n_tok / max(1, totals["bytes"]), 5),
                 "reached_target": writers["train"].total >= target,
                 "wall_s": round(time.time() - t0, 1)})
    SH.write_manifest(a.out, shards, eos, meta)
    print(json.dumps(meta, indent=2), flush=True)
    return 0 if meta["reached_target"] else 1


if __name__ == "__main__":
    sys.exit(main())
