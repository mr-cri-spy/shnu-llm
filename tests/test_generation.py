"""CPU tests for ShnuLM.generate: top-p filtering and per-row EOS stopping."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S

V = 6


class FakeLM:
    """Stand-in exposing what generate() needs; logits come from a script."""
    def __init__(self, script):
        self.cfg = SimpleNamespace(block_size=64)
        self.script = script          # fn(idx) -> (B, V) next-token logits
        self.calls = 0

    def eval(self):
        pass

    def __call__(self, idx):
        self.calls += 1
        logits = self.script(idx)                      # (B, V)
        out = torch.zeros(idx.size(0), idx.size(1), V)
        out[:, -1, :] = logits
        return out, None


def gen(script, B=1, steps=10, **kw):
    m = FakeLM(script)
    idx = torch.zeros(B, 1, dtype=torch.long)
    return S.ShnuLM.generate(m, idx, steps, **kw), m


def fixed_probs(p):
    logits = torch.log(torch.tensor(p))
    return lambda idx: logits.expand(idx.size(0), -1)


def test_top_p_zero_is_argmax():
    torch.manual_seed(0)
    out, _ = gen(fixed_probs([.1, .5, .2, .1, .05, .05]), B=4, steps=30, top_p=0.0)
    assert (out[:, 1:] == 1).all()


def test_top_p_keeps_only_nucleus():
    torch.manual_seed(0)
    # probs sorted: .6(0) .3(1) .1(2); top_p=.7 keeps tokens 0,1 only
    out, _ = gen(fixed_probs([.6, .3, .1, 1e-9, 1e-9, 1e-9]), B=8, steps=60, top_p=0.7)
    seen = set(out[:, 1:].flatten().tolist())
    assert seen == {0, 1}


def test_top_p_one_keeps_support():
    torch.manual_seed(0)
    out, _ = gen(fixed_probs([.4, .3, .3, 1e-9, 1e-9, 1e-9]), B=8, steps=60, top_p=1.0)
    assert set(out[:, 1:].flatten().tolist()) == {0, 1, 2}


def _scripted(tokens_per_row, prompt_len=1):
    """Greedy script: row r emits tokens_per_row[r][step] (then 5s)."""
    def f(idx):
        step = idx.size(1) - prompt_len
        logits = torch.full((idx.size(0), V), -1e9)
        for r, toks in enumerate(tokens_per_row):
            logits[r, toks[step] if step < len(toks) else 5] = 0.0
        return logits
    return f


EOS = 1


def test_eos_batch1_stops_and_keeps_eos():
    out, _ = gen(_scripted([[2, 3, EOS]]), B=1, steps=10, temperature=0, eos_id=EOS)
    assert out.tolist() == [[0, 2, 3, EOS]]


def test_eos_all_rows_same_step_stops_early():
    out, _ = gen(_scripted([[2, EOS], [3, EOS]]), B=2, steps=10, temperature=0, eos_id=EOS)
    assert out.shape[1] == 3


def test_eos_batch_different_steps_pads_finished_rows():
    # row0 ends at step 2, row1 at step 4; row0 must be padded with EOS, not keep generating.
    out, m = gen(_scripted([[2, EOS, 4, 4, 4], [3, 3, 3, EOS]]), B=2, steps=10,
                 temperature=0, eos_id=EOS)
    assert out.shape[1] == 1 + 4                      # stops when the last row finishes
    assert out[0].tolist() == [0, 2, EOS, EOS, EOS]
    assert out[1].tolist() == [0, 3, 3, 3, EOS]


def test_no_eos_runs_full_length():
    out, _ = gen(_scripted([[2, EOS], [3, EOS]]), B=2, steps=6, temperature=0)
    assert out.shape[1] == 7


def test_real_model_batch_generate_runs():
    cfg = S.ShnuConfig(vocab_size=64, n_layers=1, n_heads=2, d_model=16, block_size=16)
    model = S.ShnuLM(cfg)
    idx = torch.randint(0, 64, (3, 4))
    out = model.generate(idx, 8, temperature=0.9, top_k=10, top_p=0.9, eos_id=2)
    assert out.shape[0] == 3 and 4 < out.shape[1] <= 12
