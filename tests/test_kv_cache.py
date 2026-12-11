"""KV-cache parity: generate(use_cache=True) must equal the no-cache path."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S


def make(n_kv_heads=None, block=24, seed=0):
    torch.manual_seed(seed)
    cfg = S.ShnuConfig(vocab_size=64, n_layers=3, n_heads=4, n_kv_heads=n_kv_heads,
                       d_model=32, block_size=block)
    return S.ShnuLM(cfg).eval()


@pytest.mark.parametrize("kv", [None, 2, 1])
def test_incremental_logits_match_full_forward(kv):
    m = make(kv)
    ids = torch.randint(0, 64, (2, 20))
    with torch.no_grad():
        full, _ = m(ids)
        logits, _, past = m(ids[:, :7], use_cache=True)
        outs = [logits]
        for t in range(7, 20):
            logits, _, past = m(ids[:, t:t + 1], past_kv=past, use_cache=True)
            outs.append(logits)
    inc = torch.cat(outs, dim=1)
    assert inc.shape == full.shape
    assert torch.allclose(inc, full, atol=1e-5), (inc - full).abs().max()


@pytest.mark.parametrize("kv", [None, 2])
def test_greedy_generate_identical_with_cache(kv):
    m = make(kv, block=64)
    prompt = torch.tensor([[3, 1, 4, 1, 5]])
    a = m.generate(prompt.clone(), 40, temperature=0.0)
    b = m.generate(prompt.clone(), 40, temperature=0.0, use_cache=True)
    assert torch.equal(a, b)


def test_generation_crossing_block_size_matches():
    m = make(None, block=16)                       # 5 prompt + 40 new >> block 16
    prompt = torch.tensor([[3, 1, 4, 1, 5]])
    a = m.generate(prompt.clone(), 40, temperature=0.0)
    b = m.generate(prompt.clone(), 40, temperature=0.0, use_cache=True)
    assert a.shape == (1, 45) and torch.equal(a, b)


def test_prompt_longer_than_block_matches():
    m = make(None, block=16)
    prompt = torch.randint(0, 64, (1, 30))
    a = m.generate(prompt.clone(), 10, temperature=0.0)
    b = m.generate(prompt.clone(), 10, temperature=0.0, use_cache=True)
    assert torch.equal(a, b)


def test_seeded_sampling_and_batch_eos_identical():
    m = make(2, block=64)
    prompt = torch.tensor([[2, 4], [7, 9], [1, 1]])
    for eos in (None, 5):
        torch.manual_seed(7)
        a = m.generate(prompt.clone(), 30, temperature=0.9, top_k=10, top_p=0.9, eos_id=eos)
        torch.manual_seed(7)
        b = m.generate(prompt.clone(), 30, temperature=0.9, top_k=10, top_p=0.9, eos_id=eos,
                       use_cache=True)
        assert torch.equal(a, b)


def test_default_forward_signature_unchanged():
    m = make()
    out = m(torch.randint(0, 64, (1, 5)))
    assert len(out) == 2
