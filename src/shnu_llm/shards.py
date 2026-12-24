"""Token shards on disk for corpora too large to hold in RAM (Phase-3 data, roadmap 3.3).

Layout of a shard directory:
  train_00000.bin, train_00001.bin, ...   raw little-endian uint16 token ids
  val_00000.bin, ...
  manifest.json   {"dtype": "uint16", "eos_id": .., "shards": {"train": [{"file", "n_tokens", "sha256"}], "val": [...]},
                   "meta": {... provenance, counts ...}}

Documents are tokenized independently and each is followed by EOS, then concatenated. Whether a
document goes to train or val depends only on a hash of its id (``is_val_doc``), so the split is
reproducible regardless of file order and no document appears in both.

``ShardedTokens`` has the same ``get_batch(batch_size, generator)`` interface as
``data.PackedDataset``; it memory-maps shards instead of loading them.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable, Optional

import numpy as np
import torch

DTYPE = np.uint16
MANIFEST = "manifest.json"


def is_val_doc(doc_id: str, val_per_mille: int) -> bool:
    """Deterministic document-level split: ``val_per_mille`` of every 1000 ids go to val."""
    if not 0 <= val_per_mille < 1000:
        raise ValueError("val_per_mille must be in [0, 1000)")
    h = hashlib.blake2b(doc_id.encode("utf-8", "surrogatepass"), digest_size=8).digest()
    return int.from_bytes(h, "little") % 1000 < val_per_mille


class ShardWriter:
    """Accumulates token arrays and writes fixed-size uint16 shards, hashing each one."""

    def __init__(self, out_dir: str, split: str, shard_tokens: int):
        if shard_tokens < 1:
            raise ValueError("shard_tokens must be >= 1")
        self.out_dir, self.split, self.shard_tokens = out_dir, split, shard_tokens
        self.buf: list[np.ndarray] = []
        self.buf_len = 0
        self.entries: list[dict] = []
        self.total = 0
        os.makedirs(out_dir, exist_ok=True)

    def add(self, ids) -> None:
        a = np.asarray(ids, dtype=np.int64)
        if a.size and (a.min() < 0 or a.max() > np.iinfo(DTYPE).max):
            raise ValueError("token id out of uint16 range")
        a = a.astype(DTYPE)
        self.buf.append(a)
        self.buf_len += a.size
        self.total += a.size
        while self.buf_len >= self.shard_tokens:
            self._flush(self.shard_tokens)

    def _flush(self, n: int) -> None:
        flat = np.concatenate(self.buf) if len(self.buf) > 1 else self.buf[0]
        out, rest = flat[:n], flat[n:]
        name = f"{self.split}_{len(self.entries):05d}.bin"
        path = os.path.join(self.out_dir, name)
        out.tofile(path)
        self.entries.append({"file": name, "n_tokens": int(out.size),
                             "sha256": hashlib.sha256(out.tobytes()).hexdigest()})
        self.buf = [rest] if rest.size else []
        self.buf_len = int(rest.size)

    def close(self) -> list[dict]:
        if self.buf_len:
            self._flush(self.buf_len)
        return self.entries


def write_manifest(out_dir: str, shards: dict, eos_id: int, meta: Optional[dict] = None) -> dict:
    m = {"dtype": "uint16", "eos_id": int(eos_id), "shards": shards, "meta": meta or {}}
    with open(os.path.join(out_dir, MANIFEST), "w") as f:
        json.dump(m, f, indent=2)
    return m


def tokenize_documents(docs: Iterable[dict], encode_batch, eos_id: int, writers: dict,
                       val_per_mille: int, batch_docs: int = 1024,
                       stop_train_tokens: Optional[int] = None) -> dict:
    """Tokenize ``{"id", "text"}`` docs in batches and route them to ``writers['train'|'val']``.

    ``encode_batch(list[str]) -> list[list[int]]``. Stops after the batch in which train reaches
    ``stop_train_tokens`` (if given). Returns counts.
    """
    stats = {"docs": 0, "bytes": 0, "train_docs": 0, "val_docs": 0, "stopped_early": False}
    batch: list[dict] = []

    def flush():
        for d, ids in zip(batch, encode_batch([d["text"] for d in batch])):
            split = "val" if is_val_doc(str(d["id"]), val_per_mille) else "train"
            writers[split].add(list(ids) + [eos_id])
            stats[f"{split}_docs"] += 1
        batch.clear()

    for d in docs:
        if not d.get("text"):
            continue
        batch.append(d)
        stats["docs"] += 1
        stats["bytes"] += len(d["text"].encode("utf-8", "surrogatepass"))
        if len(batch) >= batch_docs:
            flush()
            if stop_train_tokens is not None and writers["train"].total >= stop_train_tokens:
                stats["stopped_early"] = True
                break
    if batch:
        flush()
    stats["train_tokens"] = writers["train"].total
    stats["val_tokens"] = writers["val"].total
    return stats


class ShardedTokens:
    """Random (block_size+1)-token windows from memory-mapped shards; windows never cross shards."""

    def __init__(self, shard_dir: str, split: str, block_size: int, device: str = "cpu",
                 verify_sha: bool = False, preload: bool = False):
        """``preload=True`` reads every shard into RAM instead of memory-mapping it. EXP-010's
        trial session showed random-window reads from Kaggle's network-mounted input disk ran at
        about 63% of the PILOT-3.2 rate, climbing as the page cache warmed; RAM removes that."""
        m = json.load(open(os.path.join(shard_dir, MANIFEST)))
        if m.get("dtype") != "uint16":
            raise ValueError(f"unsupported shard dtype {m.get('dtype')!r}")
        entries = m["shards"].get(split) or []
        self.maps, lens = [], []
        for e in entries:
            p = os.path.join(shard_dir, e["file"])
            size = os.path.getsize(p)
            if size != 2 * e["n_tokens"]:
                raise ValueError(f"{e['file']}: {size} bytes, manifest says {e['n_tokens']} tokens")
            if verify_sha:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 22), b""):
                        h.update(chunk)
                if h.hexdigest() != e["sha256"]:
                    raise ValueError(f"{e['file']}: sha256 mismatch")
            if e["n_tokens"] >= block_size + 2:
                self.maps.append(np.fromfile(p, dtype=DTYPE) if preload else np.memmap(p, dtype=DTYPE, mode="r"))
                lens.append(e["n_tokens"] - block_size - 1)
        if not self.maps:
            raise ValueError(f"no {split} shard has at least block_size+2={block_size + 2} tokens")
        self.windows = torch.tensor(lens, dtype=torch.float64)   # sampling weight per shard
        self.block_size, self.device = block_size, device
        self.n_tokens = sum(e["n_tokens"] for e in entries)
        self.eos_id = m.get("eos_id")

    def __len__(self):
        return int(self.windows.sum().item())

    def get_batch(self, batch_size: int, generator: torch.Generator):
        T = self.block_size
        which = torch.multinomial(self.windows, batch_size, replacement=True, generator=generator)
        rows = []
        for s in which.tolist():
            i = int(torch.randint(int(self.windows[s].item()), (1,), generator=generator))
            rows.append(torch.from_numpy(self.maps[s][i:i + T + 1].astype(np.int64)))
        xy = torch.stack(rows)
        x, y = xy[:, :-1].contiguous(), xy[:, 1:].contiguous()
        if self.device == "cuda":
            return x.pin_memory().to("cuda", non_blocking=True), y.pin_memory().to("cuda", non_blocking=True)
        return x.to(self.device), y.to(self.device)
