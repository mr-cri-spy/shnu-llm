"""Direct Preference Optimization (Rafailov et al., 2023) for SHNU GPT (EXP-019).

Loss per pair:  -log sigmoid(beta * ((pc - rc) - (pr - rr)))  +  nll_alpha * (-pc / n_chosen)
where pc/pr are the policy's summed log-probs of the chosen/rejected reply, rc/rr the frozen
reference's (the starting SFT model, computed once before training). The NLL term on the chosen reply
keeps its likelihood from collapsing (as in RPO), which matters for exact formats such as tool calls.
Only the final assistant turn is scored, so earlier turns of a multi-turn prompt are context.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from .sft import IGNORE_INDEX, collate, tokenize_conversation
from .sft_exp import epoch_orders, lr_at


def last_turn_only(lab: List[int]) -> List[int]:
    """Keep only the last contiguous run of trained labels (the final assistant reply and its <eos>)."""
    idx = [i for i, t in enumerate(lab) if t != IGNORE_INDEX]
    if not idx:
        raise ValueError("no assistant tokens")
    end = idx[-1]
    start = end
    while start - 1 >= 0 and lab[start - 1] != IGNORE_INDEX:
        start -= 1
    return [t if start <= i <= end else IGNORE_INDEX for i, t in enumerate(lab)]


def pair_example(tok, prompt: Sequence[Dict[str, str]], chosen: str, rejected: str, block_size: int, pid=None):
    """Tokenised pair; raises ValueError if either side does not fit or is empty."""
    if not chosen.strip() or not rejected.strip() or chosen.strip() == rejected.strip():
        raise ValueError("empty or identical replies")
    out = {"id": pid}
    for key, reply in (("c", chosen), ("r", rejected)):
        inp, lab = tokenize_conversation(tok, list(prompt) + [{"role": "assistant", "content": reply}], block_size)
        out[key] = (inp, last_turn_only(lab))
    return out


def seq_logps(model, x: torch.Tensor, y: torch.Tensor):
    """(sum log p of labelled tokens, count) per row."""
    logits, _ = model(x)
    lp = F.log_softmax(logits.float(), dim=-1)
    mask = y != IGNORE_INDEX
    tok_lp = lp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
    return tok_lp.sum(-1), mask.sum(-1)


@torch.no_grad()
def reference_logps(model, examples: List[Dict], pad_id: int, batch: int = 16, device: str = "cpu", fp16=False):
    """Adds e['ref_c'], e['ref_r'] (floats) from the current (reference) weights."""
    model.eval()
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if fp16 and device.startswith("cuda") else nullcontext
    for i in range(0, len(examples), batch):
        ex = examples[i:i + batch]
        for key in ("c", "r"):
            x, y = collate([e[key] for e in ex], pad_id)
            with ctx():
                s, _ = seq_logps(model, x.to(device), y.to(device))
            for e, v in zip(ex, s.tolist()):
                e[f"ref_{key}"] = v
    return examples


def margins(model, examples: List[Dict], pad_id: int, batch: int = 16, device: str = "cpu") -> List[float]:
    """Implicit reward margin (pc - rc) - (pr - rr) per pair, current weights vs stored reference."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(examples), batch):
            ex = examples[i:i + batch]
            s = {}
            for key in ("c", "r"):
                x, y = collate([e[key] for e in ex], pad_id)
                s[key], _ = seq_logps(model, x.to(device), y.to(device))
            rc = torch.tensor([e["ref_c"] for e in ex], device=device)
            rr = torch.tensor([e["ref_r"] for e in ex], device=device)
            out += ((s["c"] - rc) - (s["r"] - rr)).tolist()
    return out


def train_dpo(model, examples: List[Dict], *, beta: float, nll_alpha: float, epochs: int, batch: int, lr: float,
              warmup: int, min_ratio: float, weight_decay: float, betas, clip: float, seed: int, pad_id: int,
              device: str = "cpu", fp16: bool = False) -> Dict:
    """Train in place on examples that carry ref_c / ref_r. Raises on a non-finite loss."""
    torch.manual_seed(seed)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=tuple(betas))
    use_amp = fp16 and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctx = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_amp else nullcontext
    per_epoch = -(-len(examples) // batch)
    total = epochs * per_epoch
    log = {"steps": total, "loss": [], "dpo": [], "nll": [], "acc": []}
    model.train()
    step = 0
    for order in epoch_orders(len(examples), epochs, seed):
        for b in range(per_epoch):
            ex = [examples[i] for i in order[b * batch:(b + 1) * batch]]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, lr, warmup, min_ratio)
            xc, yc = collate([e["c"] for e in ex], pad_id)
            xr, yr = collate([e["r"] for e in ex], pad_id)
            rc = torch.tensor([e["ref_c"] for e in ex], device=device)
            rr = torch.tensor([e["ref_r"] for e in ex], device=device)
            with ctx():
                pc, nc = seq_logps(model, xc.to(device), yc.to(device))
                pr, _ = seq_logps(model, xr.to(device), yr.to(device))
            m = (pc - rc) - (pr - rr)
            dpo = -F.logsigmoid(beta * m).mean()
            nll = (-pc / nc.clamp(min=1)).mean()
            loss = dpo + nll_alpha * nll
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            log["loss"].append(round(loss.item(), 6))
            log["dpo"].append(round(dpo.item(), 6))
            log["nll"].append(round(nll.item(), 6))
            log["acc"].append(round((m > 0).float().mean().item(), 4))
            step += 1
    model.eval()
    return log
