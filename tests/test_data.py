import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm.data import clean_records, train_val_split


def test_split_exact_sizes_no_overlap():
    ids = np.arange(100)
    tr, va = train_val_split(ids, 0.1)
    assert len(tr) == 90 and len(va) == 10
    assert np.array_equal(np.concatenate([tr, va]), ids)


def test_split_tiny_stream_raises():
    with pytest.raises(ValueError):
        train_val_split(np.arange(10), 0.05)


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1, 1.5])
def test_split_bad_ratio_raises(ratio):
    with pytest.raises(ValueError):
        train_val_split(np.arange(100), ratio)


def test_clean_records_stats():
    kept, st = clean_records(["a b", "a b", "  ", "", "a\r\nb", "x"], min_chars=2)
    assert kept == ["a b", "a\nb"]
    assert st["removed_dup"] == 1
    assert st["removed_empty"] == 2
    assert st["removed_short"] == 1


def test_dedup_stable_across_hash_seeds():
    code = ("import json;from shnu_llm.data import clean_records;"
            "k,s=clean_records(['a b','a b','c d','c d','e'],1);print(json.dumps([k,s]))")
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    outs = set()
    for seed in ("1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=src)
        outs.add(subprocess.run([sys.executable, "-c", code], env=env,
                                capture_output=True, text=True, check=True).stdout)
    assert len(outs) == 1


def test_packed_dataset_too_short_raises():
    from shnu_llm.data import PackedDataset
    with pytest.raises(ValueError, match="too short"):
        PackedDataset(np.arange(10), block_size=16, device="cpu")
    with pytest.raises(ValueError):
        PackedDataset(np.arange(17), block_size=16, device="cpu")  # needs >= 18


def test_packed_dataset_minimum_works():
    import torch
    from shnu_llm.data import PackedDataset
    ds = PackedDataset(np.arange(18), block_size=16, device="cpu")
    assert len(ds) == 1
    x, y = ds.get_batch(2, torch.Generator().manual_seed(0))
    assert x.shape == (2, 16) and torch.equal(y[:, :-1], x[:, 1:])
