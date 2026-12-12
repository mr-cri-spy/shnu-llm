"""Phase 0(a): batch-1 generate() output is bit-identical to the pre-8cd1354 algorithm.

evaluation/evaluate.py generates one prompt at a time (sample_text builds a [1, T]
tensor), so the per-row EOS fix cannot change the frozen v0.2.0 repetition value.
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = S.ShnuConfig(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=32)
    return S.ShnuLM(cfg).eval()


@torch.no_grad()
def generate_pre_fix(model, idx, max_new_tokens, temperature=1.0, top_k=None,
                     top_p=None, eos_id=None):
    """Verbatim copy of ShnuLM.generate as of 71e5053^ (before commit 8cd1354)."""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.cfg.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum - probs > top_p
                sorted_logits[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter(
                    1, sorted_idx, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and (next_id == eos_id).all():
            break
    return idx


def _eos_candidates(model, prompt):
    free = model.generate(prompt, 20, temperature=0.0)
    return [None, int(free[0, prompt.size(1) + 3]), 63]   # None, hit at step 4, rarely hit


def test_greedy_batch1_bit_identical_incl_eos_stop():
    model = tiny_model()
    prompt = torch.tensor([[5, 9, 11]])
    stopped = False
    for eos in _eos_candidates(model, prompt):
        a = model.generate(prompt.clone(), 20, temperature=0.0, eos_id=eos)
        b = generate_pre_fix(model, prompt.clone(), 20, temperature=0.0, eos_id=eos)
        assert torch.equal(a, b)
        stopped = stopped or (eos is not None and a.size(1) < 3 + 20)
    assert stopped, "test must exercise an early EOS stop"


def test_sampled_batch1_bit_identical_same_seed():
    model = tiny_model(1)
    prompt = torch.tensor([[2, 4]])
    for kw in ({}, {"top_k": 8}, {"top_p": 0.9}, {"top_k": 8, "top_p": 0.8}):
        for eos in (None, 7):
            torch.manual_seed(123)
            a = model.generate(prompt.clone(), 25, temperature=0.8, eos_id=eos, **kw)
            torch.manual_seed(123)
            b = generate_pre_fix(model, prompt.clone(), 25, temperature=0.8, eos_id=eos, **kw)
            assert torch.equal(a, b), kw


def test_sample_text_uses_batch_size_one():
    """evaluate_generation -> sample_text must hand generate() a [1, T] tensor."""
    seen = []

    class Tok:
        def encode(self, p):
            return type("E", (), {"ids": [1, 2, 3]})()
        def decode(self, ids):
            return " ".join(map(str, ids))
        def token_to_id(self, t):
            return 0

    class M:
        def generate(self, idx, **kw):
            seen.append(tuple(idx.shape))
            return idx

    S.sample_text(M(), Tok(), None, "cpu", "x", 5, temperature=0.0, eos_id=3)
    assert seen == [(1, 3)]
