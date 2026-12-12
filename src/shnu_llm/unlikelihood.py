"""Token-level unlikelihood loss (Welleck et al., 2019, "Neural Text Generation with
Unlikelihood Training"), used by EXP-004 to discourage repeating earlier context tokens.

For each position t predicting target y_t, the negative candidates C_t are the distinct
tokens already present in the input up to and including position t, minus y_t itself:

    L_UL = - (1/N) * sum_t sum_{c in C_t} log(1 - p(c | x_<=t))
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def unlikelihood_candidates(inputs: torch.Tensor, targets: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Bool mask (B, T, V): token v was seen in inputs[:, :t+1] and v != targets[:, t]."""
    seen = F.one_hot(inputs, vocab_size).bool()
    seen = torch.cummax(seen.to(torch.uint8), dim=1).values.bool()
    seen.scatter_(2, targets.unsqueeze(-1), False)
    return seen


def token_unlikelihood_loss(logits: torch.Tensor, inputs: torch.Tensor, targets: torch.Tensor,
                            eps: float = 1e-5) -> torch.Tensor:
    """Mean over positions of -sum_c log(1 - p_c). logits: (B, T, V)."""
    probs = logits.float().softmax(-1)
    cand = unlikelihood_candidates(inputs, targets, logits.size(-1))
    one_minus = torch.clamp(1.0 - probs, min=eps)
    return -(torch.log(one_minus) * cand).sum() / (inputs.size(0) * inputs.size(1))
