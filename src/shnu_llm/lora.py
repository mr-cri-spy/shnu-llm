"""Minimal LoRA (Hu et al. 2021, arXiv 2106.09685) for torch ``nn.Linear`` layers, with no extra dependency
(EXP-032: peft on the Kaggle image refuses to load beside its torchao).

``apply_lora`` freezes every parameter of the model and wraps the named linear layers: y = W x + (alpha/r) B A x,
A (r x in) Kaiming-uniform, B (out x r) zero, so the wrapped model starts equal to the original.
``merge_lora`` folds B A back into W and restores plain ``nn.Linear`` layers; ``lora_state_dict`` holds only A and B.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.base(x)
        z = self.drop(x).to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()
        return out + (z * self.scale).to(out.dtype)


def apply_lora(model: nn.Module, targets: Sequence[str], r: int, alpha: float, dropout: float = 0.0) -> List[str]:
    """Wrap every ``nn.Linear`` whose attribute name is in ``targets``. Returns the wrapped module names."""
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            if child in targets and isinstance(sub, nn.Linear):
                setattr(mod, child, LoRALinear(sub, r, alpha, dropout))
                names.append(f"{name}.{child}" if name else child)
    if not names:
        raise ValueError(f"no nn.Linear named {list(targets)} in the model")
    return names


def lora_parameters(model: nn.Module):
    return [p for n, p in model.named_parameters() if n.endswith("lora_A") or n.endswith("lora_B")]


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters()
            if n.endswith("lora_A") or n.endswith("lora_B")}


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """W <- W + (alpha/r) B A in every LoRALinear, which is replaced by its base layer."""
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            if isinstance(sub, LoRALinear):
                w = sub.base.weight
                w.copy_((w.float() + sub.scale * (sub.lora_B @ sub.lora_A)).to(w.dtype))
                setattr(mod, child, sub.base)
    return model
