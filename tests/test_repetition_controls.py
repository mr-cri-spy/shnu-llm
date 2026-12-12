"""EXP-002 decoding controls: defaults are exact no-ops; controls behave as specified."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.model import apply_repetition_controls


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = S.ShnuConfig(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=32)
    return S.ShnuLM(cfg).eval()


def test_defaults_are_bitwise_noop():
    m = tiny()
    idx = torch.tensor([[1, 2, 3]])
    a = m.generate(idx.clone(), 20, temperature=0.0)
    b = m.generate(idx.clone(), 20, temperature=0.0, repetition_penalty=1.0, no_repeat_ngram_size=0)
    assert torch.equal(a, b)


def test_penalty_math():
    logits = torch.tensor([[2.0, -2.0, 1.0, 3.0]])
    out = apply_repetition_controls(logits.clone(), torch.tensor([[0, 1]]), 2.0, 0)
    assert torch.allclose(out, torch.tensor([[1.0, -4.0, 1.0, 3.0]]))


def test_no_repeat_ngram_bans_completing_token():
    # history 5 6 7 ... 5 6 -> with n=3, token 7 would repeat trigram (5,6,7)
    idx = torch.tensor([[5, 6, 7, 8, 5, 6]])
    out = apply_repetition_controls(torch.zeros(1, 16), idx, 1.0, 3)
    assert out[0, 7] == -float("inf")
    assert torch.isfinite(out[0, [i for i in range(16) if i != 7]]).all()


def test_no_repeat_ngram_generation_has_no_repeated_trigram():
    m = tiny()
    out = m.generate(torch.tensor([[1, 2, 3]]), 25, temperature=0.0, no_repeat_ngram_size=3)[0].tolist()
    tri = list(zip(out, out[1:], out[2:]))
    assert len(tri) == len(set(tri))


def test_invalid_penalty_rejected():
    import pytest
    with pytest.raises(ValueError):
        apply_repetition_controls(torch.zeros(1, 4), torch.tensor([[0]]), -1.0, 0)
