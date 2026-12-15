"""Token shards: deterministic split, exact round trip, manifest checks, batch sampling."""
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import shards as SH  # noqa: E402

EOS = 3


def fake_encode(texts):
    return [[10 + (ord(c) % 50) for c in t] for t in texts]


def docs(n):
    return [{"id": f"doc-{i}", "text": f"text number {i} " * (1 + i % 4)} for i in range(n)]


def build(tmp, n=200, shard_tokens=500, val=100, stop=None):
    w = {s: SH.ShardWriter(str(tmp), s, shard_tokens) for s in ("train", "val")}
    st = SH.tokenize_documents(docs(n), fake_encode, EOS, w, val, batch_docs=16, stop_train_tokens=stop)
    SH.write_manifest(str(tmp), {s: w[s].close() for s in w}, EOS, {"stats": st})
    return st


def test_split_is_deterministic_and_proportional():
    ids = [f"x{i}" for i in range(20000)]
    a = [SH.is_val_doc(i, 5) for i in ids]
    assert a == [SH.is_val_doc(i, 5) for i in ids]
    assert 0.003 < sum(a) / len(a) < 0.007
    assert not any(SH.is_val_doc(i, 0) for i in ids)
    with pytest.raises(ValueError):
        SH.is_val_doc("x", 1000)


def test_roundtrip_exact_and_no_doc_in_both(tmp_path):
    st = build(tmp_path)
    m = json.load(open(tmp_path / "manifest.json"))
    got = {s: np.concatenate([np.fromfile(tmp_path / e["file"], dtype=np.uint16) for e in m["shards"][s]])
           for s in ("train", "val")}
    exp = {"train": [], "val": []}
    for d in docs(200):
        exp["val" if SH.is_val_doc(d["id"], 100) else "train"] += fake_encode([d["text"]])[0] + [EOS]
    for s in ("train", "val"):
        assert got[s].tolist() == exp[s]
    assert st["train_docs"] + st["val_docs"] == 200 and st["val_docs"] > 0
    assert all(e["n_tokens"] == 500 for e in m["shards"]["train"][:-1])


def test_stop_train_tokens(tmp_path):
    st = build(tmp_path, n=2000, stop=3000)
    assert st["stopped_early"] and 3000 <= st["train_tokens"] < 3000 + 16 * 80


def test_reader_batches_and_integrity(tmp_path):
    build(tmp_path)
    ds = SH.ShardedTokens(str(tmp_path), "train", block_size=32, verify_sha=True)
    x, y = ds.get_batch(8, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (8, 32) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])
    x2, _ = ds.get_batch(8, torch.Generator().manual_seed(0))
    assert torch.equal(x, x2)
    m = json.load(open(tmp_path / "manifest.json"))
    f = tmp_path / m["shards"]["train"][0]["file"]
    b = bytearray(f.read_bytes()); b[0] ^= 1; f.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="sha256"):
        SH.ShardedTokens(str(tmp_path), "train", block_size=32, verify_sha=True)
    f.write_bytes(bytes(b[:-2]))
    with pytest.raises(ValueError, match="bytes"):
        SH.ShardedTokens(str(tmp_path), "train", block_size=32)


def test_writer_rejects_out_of_range(tmp_path):
    w = SH.ShardWriter(str(tmp_path), "train", 10)
    with pytest.raises(ValueError):
        w.add([70000])


def test_preload_matches_memmap(tmp_path):
    build(tmp_path)
    a = SH.ShardedTokens(str(tmp_path), "train", block_size=32)
    b = SH.ShardedTokens(str(tmp_path), "train", block_size=32, preload=True)
    assert isinstance(b.maps[0], np.ndarray) and not isinstance(b.maps[0], np.memmap)
    xa, ya = a.get_batch(8, torch.Generator().manual_seed(3))
    xb, yb = b.get_batch(8, torch.Generator().manual_seed(3))
    assert torch.equal(xa, xb) and torch.equal(ya, yb)
