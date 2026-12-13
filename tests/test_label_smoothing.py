"""Label-smoothing option (EXP-007 prerequisite): default 0.0 must equal the old loss exactly."""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S


def _model():
    cfg = S.ShnuConfig(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=16)
    torch.manual_seed(0)
    return S.ShnuLM(cfg).eval()


def test_default_is_unsmoothed_cross_entropy():
    m = _model()
    x = torch.randint(0, 64, (2, 16))
    logits, loss = m(x[:, :-1].contiguous(), x[:, 1:].contiguous())
    ref = F.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.equal(loss, ref)
    _, loss0 = m(x[:, :-1].contiguous(), x[:, 1:].contiguous(), label_smoothing=0.0)
    assert torch.equal(loss, loss0)


def test_smoothing_changes_loss_and_matches_torch():
    m = _model()
    x = torch.randint(0, 64, (2, 16))
    logits, loss = m(x[:, :-1].contiguous(), x[:, 1:].contiguous())
    _, ls = m(x[:, :-1].contiguous(), x[:, 1:].contiguous(), label_smoothing=0.1)
    ref = F.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1), label_smoothing=0.1)
    assert torch.allclose(ls, ref, atol=1e-6)
    assert not torch.equal(ls, loss)
