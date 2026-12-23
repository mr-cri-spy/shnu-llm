"""Knowledge distillation loss (EXP-015, docs/experiments/EXP-015.md).

loss = (1 - alpha) * CE(student, targets) + alpha * T^2 * KL(teacher || student)

Both distributions are computed in fp32 at temperature T. KL is averaged over token positions
(``batchmean`` over the flattened (B*T, V) rows), so with alpha = 0 the loss equals plain
next-token cross-entropy exactly.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor,
                 alpha: float, temperature: float = 1.0) -> torch.Tensor:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"student {tuple(student_logits.shape)} and teacher "
                         f"{tuple(teacher_logits.shape)} logits differ in shape")
    V = student_logits.size(-1)
    s = student_logits.float().reshape(-1, V)
    ce = F.cross_entropy(s, targets.reshape(-1))
    if alpha == 0.0:
        return ce
    t = teacher_logits.detach().float().reshape(-1, V)
    ls = F.log_softmax(s / temperature, dim=-1)
    lt = F.log_softmax(t / temperature, dim=-1)
    kl = F.kl_div(ls, lt, log_target=True, reduction="batchmean") * temperature ** 2
    return (1.0 - alpha) * ce + alpha * kl
