"""Compute-efficiency options for pretraining: the Muon optimizer and a WSD schedule.

Both are opt-in. With the defaults (``optimizer="adamw"``, ``lr_schedule="cosine"``)
``train()`` behaves exactly as before.

Muon
    Keller Jordan's MomentUm Orthogonalized by Newton-Schulz optimizer
    (https://kellerjordan.github.io/posts/muon/), with the two changes from
    "Muon is Scalable for LLM Training" (Liu et al., 2025, arXiv:2502.16982):
    decoupled weight decay, and an update scaled by ``0.2 * sqrt(max(rows, cols))``
    so its RMS matches AdamW's and the AdamW learning rate and weight decay can be
    reused unchanged. That paper reports Muon needing about 52 % of AdamW's training
    FLOPs to reach the same loss under compute-optimal training (models up to a few
    billion parameters). Whether that holds at SHNU's 34M-125M scale is what EXP-014
    measures; nothing here is evidence of a gain.

    Muon only updates 2-D weight matrices inside the transformer blocks. Embeddings
    (tied with the output head), RMSNorm gains and any 1-D parameter keep AdamW, as
    in the references. Both live in one optimizer object, so ``GradScaler``,
    ``state_dict`` save/load and checkpoint resume work unchanged.

WSD (warmup-stable-decay)
    Linear warmup, a constant learning rate, then a short decay to the floor
    (Wen et al., 2024, arXiv:2410.05192; the ``1-sqrt`` cooldown shape follows
    Hägele et al., 2024, arXiv:2405.18392). The stable phase does not depend on the
    final step count, so a run can be extended, and a decayed model can be produced
    from any stable checkpoint. That suits training split across many short free-GPU
    sessions.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch

OPTIMIZERS = ("adamw", "muon")
SCHEDULES = ("cosine", "wsd")
WSD_SHAPES = ("1-sqrt", "linear")

# quintic Newton-Schulz coefficients from the Muon reference implementation
_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately orthogonalize a 2-D matrix (push its singular values towards 1).

    Runs in float32 so it works on GPUs without fast bfloat16 (e.g. the T4).
    The result has singular values roughly in [0.7, 1.2], which is what Muon needs;
    it is not an exact polar decomposition.
    """
    if G.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {tuple(G.shape)}")
    a, b, c = _NS_COEFFS
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for parameter groups with ``use_muon=True``, AdamW for the rest.

    Group options: ``lr``, ``weight_decay``, ``use_muon``; Muon groups also take
    ``momentum``, ``nesterov``, ``ns_steps``; AdamW groups take ``betas``, ``eps``.
    """

    def __init__(self, param_groups, lr: float = 3e-4, weight_decay: float = 0.0,
                 momentum: float = 0.95, nesterov: bool = True, ns_steps: int = 5,
                 betas=(0.9, 0.95), eps: float = 1e-8):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=betas, eps=eps, use_muon=False)
        super().__init__(param_groups, defaults)
        for g in self.param_groups:
            if g["use_muon"]:
                for p in g["params"]:
                    if p.ndim != 2:
                        raise ValueError("Muon groups may only hold 2-D weight matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for g in self.param_groups:
            lr, wd = g["lr"], g["weight_decay"]
            if g["use_muon"]:
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    buf = state["momentum_buffer"]
                    grad = p.grad.float()
                    buf.mul_(g["momentum"]).add_(grad)
                    upd = grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                    upd = zeropower_via_newtonschulz5(upd, steps=g["ns_steps"])
                    upd = upd * (0.2 * math.sqrt(max(p.size(0), p.size(1))))
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(p.dtype), alpha=-lr)
            else:
                beta1, beta2 = g["betas"]
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    t = state["step"]
                    grad = p.grad.float()
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    bc1 = 1 - beta1 ** t
                    bc2 = 1 - beta2 ** t
                    denom = (state["exp_avg_sq"] / bc2).sqrt_().add_(g["eps"])
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_((state["exp_avg"] / bc1 / denom).to(p.dtype), alpha=-lr)
        return loss


def split_muon_params(model) -> tuple:
    """Return (muon_params, adamw_decay, adamw_no_decay) for a ShnuLM-style model.

    Muon: 2-D weights inside ``model.blocks``. AdamW with decay: other 2-D weights
    (the tied embedding / output head). AdamW without decay: 1-D parameters.
    Each parameter appears exactly once, even when weights are tied.
    """
    block_ids = set()
    if hasattr(model, "blocks"):
        for p in model.blocks.parameters():
            block_ids.add(id(p))
    muon, decay, no_decay = [], [], []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and id(p) in block_ids:
            muon.append(p)
        elif p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return muon, decay, no_decay


def build_optimizer(model, cfg, name: str = "adamw", muon_momentum: float = 0.95,
                    muon_ns_steps: int = 5):
    """Optimizer factory. ``"adamw"`` is the existing v0.2 optimizer, unchanged."""
    if name not in OPTIMIZERS:
        raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {name!r}")
    if name == "adamw":
        from .training import configure_optimizer
        return configure_optimizer(model, cfg)
    muon, decay, no_decay = split_muon_params(model)
    if not muon:
        raise ValueError("model has no 2-D block weights for Muon")
    groups = [
        {"params": muon, "use_muon": True, "weight_decay": cfg.weight_decay,
         "momentum": muon_momentum, "ns_steps": muon_ns_steps},
        {"params": decay, "use_muon": False, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "use_muon": False, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    return MuonAdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


def wsd_lr(step: int, cfg, decay_frac: float = 0.2, shape: str = "1-sqrt") -> float:
    """Warmup-stable-decay learning rate at ``step`` (0-based) for a run of ``cfg.max_steps``."""
    if not 0 < decay_frac <= 1:
        raise ValueError(f"decay_frac must be in (0, 1], got {decay_frac}")
    if shape not in WSD_SHAPES:
        raise ValueError(f"shape must be one of {WSD_SHAPES}, got {shape!r}")
    lo = cfg.lr * cfg.min_lr_ratio
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return lo
    decay_steps = max(1, int(round(decay_frac * cfg.max_steps)))
    decay_start = max(cfg.warmup_steps, cfg.max_steps - decay_steps)
    if step < decay_start:
        return cfg.lr
    frac = (step - decay_start) / max(1, cfg.max_steps - decay_start)
    keep = 1.0 - math.sqrt(frac) if shape == "1-sqrt" else 1.0 - frac
    return lo + (cfg.lr - lo) * keep


def lr_at(step: int, cfg, schedule: str = "cosine", wsd_decay_frac: float = 0.2,
          wsd_shape: str = "1-sqrt") -> float:
    if schedule not in SCHEDULES:
        raise ValueError(f"lr_schedule must be one of {SCHEDULES}, got {schedule!r}")
    if schedule == "cosine":
        from .training import get_lr
        return get_lr(step, cfg)
    return wsd_lr(step, cfg, wsd_decay_frac, wsd_shape)


def count_params(params: Iterable) -> int:
    return sum(p.numel() for p in params)
