import numpy as np
import pytest
from shnu_llm.data import mix_token_streams

A = np.zeros(10_000, dtype=np.int64)
B = np.ones(3_000, dtype=np.int64)


def test_exact_length_deterministic_and_fraction():
    m1, st = mix_token_streams([A, B], [0.9, 0.1], 100_000, seed=7)
    m2, _ = mix_token_streams([A, B], [0.9, 0.1], 100_000, seed=7)
    assert len(m1) == 100_000 and np.array_equal(m1, m2)
    assert st["total"] == 100_000 and sum(st["per_stream"]) == 100_000
    assert abs(st["fractions"][1] - 0.1) < 0.02
    assert abs(m1.mean() - st["fractions"][1]) < 1e-9


def test_seed_changes_order_and_short_stream_cycles():
    m1, _ = mix_token_streams([A, B], [0.5, 0.5], 50_000, seed=1)
    m2, _ = mix_token_streams([A, B], [0.5, 0.5], 50_000, seed=2)
    assert not np.array_equal(m1, m2)
    assert (m1 == 1).sum() > len(B)  # B (3k tokens) was cycled


def test_weight_one_zero_equals_first_stream_prefix_cycle():
    m, st = mix_token_streams([np.arange(1000), B], [1, 0], 2500, chunk=100)
    assert st["per_stream"] == [2500, 0]
    assert np.array_equal(m, np.arange(2500) % 1000)


def test_bad_inputs():
    with pytest.raises(ValueError):
        mix_token_streams([A], [1, 2], 10)
    with pytest.raises(ValueError):
        mix_token_streams([A, B], [0, 0], 10)
    with pytest.raises(ValueError):
        mix_token_streams([A, np.array([], dtype=np.int64)], [1, 1], 10)
