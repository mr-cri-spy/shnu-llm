import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm.unlikelihood import token_unlikelihood_loss, unlikelihood_candidates


def test_candidates_exclude_target_and_unseen():
    x = torch.tensor([[1, 2, 1, 3]])
    y = torch.tensor([[2, 1, 3, 2]])
    c = unlikelihood_candidates(x, y, 5)
    assert c[0, 0].nonzero().flatten().tolist() == [1]          # seen {1}, target 2
    assert c[0, 1].nonzero().flatten().tolist() == [2]          # seen {1,2}, target 1 excluded
    assert c[0, 3].nonzero().flatten().tolist() == [1, 3]       # seen {1,2,3}, target 2 excluded
    assert not c[0, :, 0].any() and not c[0, :, 4].any()        # never-seen tokens never penalised


def test_zero_when_no_candidates():
    x = torch.tensor([[1, 2, 3]]); y = torch.tensor([[2, 3, 4]])
    # position 0: seen {1}, target 2 -> candidate 1. Make p(1) ~ 0 everywhere.
    logits = torch.zeros(1, 3, 6); logits[..., 1:4] = -1e4
    assert token_unlikelihood_loss(logits, x, y).item() < 1e-3


def test_gradient_pushes_down_repeated_token():
    x = torch.tensor([[1, 2]]); y = torch.tensor([[2, 3]])
    logits = torch.zeros(1, 2, 5, requires_grad=True)
    token_unlikelihood_loss(logits, x, y).backward()
    assert logits.grad[0, 1, 1] > 0 and logits.grad[0, 1, 2] > 0   # seen, non-target: pushed down
    assert logits.grad[0, 1, 3] < 0                                 # target: relatively up


def test_loss_grows_with_mass_on_repeats():
    x = torch.tensor([[1, 1]]); y = torch.tensor([[2, 2]])
    lo = torch.zeros(1, 2, 4); hi = torch.zeros(1, 2, 4); hi[..., 1] = 5.0
    assert token_unlikelihood_loss(hi, x, y) > token_unlikelihood_loss(lo, x, y)
