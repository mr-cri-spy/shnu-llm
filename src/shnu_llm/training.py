"""Training loop, learning-rate schedule, checkpointing and validation."""
from __future__ import annotations

import os
import json
import time
import math
from dataclasses import asdict
from typing import Optional

import numpy as np
import torch

from .config import ShnuConfig
from .utils import resolve_dtype
from .generation import sample_text
from .provenance import start_provenance


def get_lr(step: int, cfg: ShnuConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.lr * cfg.min_lr_ratio
    ratio = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return cfg.lr * cfg.min_lr_ratio + coeff * (cfg.lr - cfg.lr * cfg.min_lr_ratio)


def configure_optimizer(model, cfg: ShnuConfig):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2))


@torch.no_grad()
def estimate_loss(model, datasets: dict, cfg: ShnuConfig, gen: torch.Generator, ctx):
    model.eval()
    out = {}
    for split, ds in datasets.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = ds.get_batch(cfg.batch_size, gen)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(path, model, optimizer, cfg, step, best_val, log, rng_state=None, extra=None,
                    provenance=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(cfg),
        "step": step,
        "best_val": best_val,
        "log": log,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
    }
    if extra:
        ckpt.update(extra)
    if provenance is not None:
        ckpt["provenance"] = provenance
    if rng_state is not None:
        ckpt["cuda_rng_state"] = rng_state
    elif torch.cuda.is_available():
        ckpt["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    # write atomically so an interrupted save can never corrupt the checkpoint
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def prune_checkpoints(ckpt_dir: str, keep_last: int = 2):
    """Keep only the newest `keep_last` numbered step checkpoints (checkpoint_latest.pt
    and checkpoint_best.pt are never pruned), bounding durable storage."""
    import glob
    if keep_last is None or keep_last < 0:
        return
    steps = sorted(glob.glob(os.path.join(ckpt_dir, "checkpoint_step_*.pt")),
                   key=lambda p: int("".join(filter(str.isdigit, os.path.basename(p))) or 0))
    for old in steps[:-keep_last] if keep_last else steps:
        try:
            os.remove(old)
        except OSError:
            pass


def _emit(status_cb, event: str, **kw):
    """Best-effort status callback: never let a status write break training."""
    if status_cb is None:
        return
    try:
        status_cb(event, **kw)
    except Exception:
        pass


def train(model, datasets, cfg: ShnuConfig, device: str,
          resume_from: Optional[str] = None, verbose: bool = True,
          tokenizer=None, eos_id=None, sample_prompt="\n", keep_last_checkpoints: int = 2,
          status_cb=None, label_smoothing: float = 0.0, optimizer: str = "adamw",
          lr_schedule: str = "cosine", wsd_decay_frac: float = 0.2, wsd_shape: str = "1-sqrt"):
    """Train ``model``. ``optimizer``/``lr_schedule`` default to the v0.2 recipe
    (AdamW, cosine); ``"muon"`` and ``"wsd"`` are the opt-in options in
    ``shnu_llm.optim`` (EXP-014). Non-default options are stored in checkpoints
    and must match on resume."""
    from .optim import build_optimizer, lr_at
    train_options = {"optimizer": optimizer, "lr_schedule": lr_schedule,
                     "wsd_decay_frac": wsd_decay_frac, "wsd_shape": wsd_shape}
    default_options = {"optimizer": "adamw", "lr_schedule": "cosine",
                       "wsd_decay_frac": 0.2, "wsd_shape": "1-sqrt"}
    # checkpoints of the default recipe stay byte-for-byte in the v0.2 layout
    ckpt_extra = None if train_options == default_options else {"train_options": train_options}
    lr_at(0, cfg, lr_schedule, wsd_decay_frac, wsd_shape)  # validate options before any work
    os.makedirs(os.path.join(cfg.out_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(cfg.out_dir, "samples"), exist_ok=True)
    os.makedirs(os.path.join(cfg.out_dir, "logs"), exist_ok=True)

    model.to(device)
    opt = build_optimizer(model, cfg, optimizer)
    ptdtype = resolve_dtype(cfg, device)
    use_amp = device == "cuda" and ptdtype in (torch.float16, torch.bfloat16)
    ctx = (torch.autocast(device_type="cuda", dtype=ptdtype) if use_amp
           else torch.autocast(device_type="cpu", dtype=torch.bfloat16)
           if device == "cpu" and ptdtype == torch.bfloat16
           else _nullcontext())
    scaler = torch.amp.GradScaler(enabled=(use_amp and ptdtype == torch.float16))

    start_step, best_val = 0, float("inf")
    log = {"step": [], "train_loss": [], "val_loss": [], "lr": []}
    if resume_from and os.path.exists(resume_from):
        prev = torch.load(resume_from, map_location="cpu", weights_only=False).get(
            "train_options", default_options)
        if prev != train_options:
            raise ValueError(f"cannot resume {resume_from}: it was trained with {prev}, "
                             f"this run asks for {train_options}")
        ckpt = load_checkpoint(resume_from, model, opt, map_location=device)
        start_step = ckpt.get("step", 0)
        best_val = ckpt.get("best_val", float("inf"))
        log = ckpt.get("log", log)
        # restore RNG state where available so a resumed run continues the same stream
        try:
            if ckpt.get("torch_rng_state") is not None:
                torch.set_rng_state(ckpt["torch_rng_state"].to("cpu") if hasattr(ckpt["torch_rng_state"], "to")
                                    else ckpt["torch_rng_state"])
            if ckpt.get("numpy_rng_state") is not None:
                np.random.set_state(ckpt["numpy_rng_state"])
            if device == "cuda" and ckpt.get("cuda_rng_state") is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        except Exception as e:
            if verbose:
                print(f"[resume] RNG restore skipped ({e!r})")
        if verbose:
            print(f"[resume] from step {start_step} (best_val={best_val:.4f}); RNG restored")

    # proof of starting point: hash of this run's step-0 weights, carried forward on resume
    if resume_from and os.path.exists(resume_from):
        provenance = ckpt.get("provenance")
    else:
        provenance = start_provenance(model)

    _emit(status_cb, "resume" if (resume_from and os.path.exists(resume_from)) else "start",
          step=start_step, best_val=best_val)

    gen = torch.Generator().manual_seed(cfg.seed + start_step)
    model.train()
    t0 = time.time()
    tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * cfg.block_size
    running = None

    for step in range(start_step, cfg.max_steps):
        lr = lr_at(step, cfg, lr_schedule, wsd_decay_frac, wsd_shape)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for _ in range(cfg.grad_accum_steps):
            x, y = datasets["train"].get_batch(cfg.batch_size, gen)
            with ctx:
                # label smoothing applies to the TRAIN loss only; val/eval stay unsmoothed
                _, loss = model(x, y, label_smoothing=label_smoothing)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            loss_accum += loss.item()
        if cfg.grad_clip > 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()

        running = loss_accum if running is None else 0.9 * running + 0.1 * loss_accum
        if verbose and step % cfg.log_interval == 0:
            dt = time.time() - t0
            tps = tokens_per_step * (step - start_step + 1) / max(dt, 1e-9)
            mem = (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0
            print(f"step {step:5d} | loss {loss_accum:.4f} | ema {running:.4f} "
                  f"| lr {lr:.2e} | {tps:8.0f} tok/s | {mem:.2f}GB")

        # periodic validation
        if step > 0 and step % cfg.eval_interval == 0:
            metrics = estimate_loss(model, datasets, cfg, gen, ctx)
            log["step"].append(step)
            log["train_loss"].append(metrics["train"])
            log["val_loss"].append(metrics["val"])
            log["lr"].append(lr)
            if verbose:
                print(f"  >> eval step {step}: train {metrics['train']:.4f} "
                      f"val {metrics['val']:.4f} ppl {math.exp(metrics['val']):.2f}")
            if metrics["val"] < best_val:
                best_val = metrics["val"]
                save_checkpoint(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_best.pt"),
                                model, opt, cfg, step, best_val, log, extra=ckpt_extra, provenance=provenance)
            _emit(status_cb, "eval", step=step, train_loss=metrics["train"],
                  val_loss=metrics["val"], best_val=best_val)

        # periodic sampling
        if tokenizer is not None and step > 0 and step % cfg.sample_interval == 0:
            sample = sample_text(model, tokenizer, cfg, device, sample_prompt,
                                 max_new_tokens=120, temperature=0.8, top_k=50, eos_id=eos_id)
            with open(os.path.join(cfg.out_dir, "samples", f"step_{step}.txt"), "w") as f:
                f.write(sample)
            if verbose:
                print(f"  >> sample @ {step}: {sample[:120]!r}")

        # periodic checkpoint (bounded storage: keep only the newest `keep_last_checkpoints`)
        if step > 0 and step % cfg.checkpoint_interval == 0:
            save_checkpoint(os.path.join(cfg.out_dir, "checkpoints", f"checkpoint_step_{step:06d}.pt"),
                            model, opt, cfg, step, best_val, log, extra=ckpt_extra, provenance=provenance)
            save_checkpoint(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"),
                            model, opt, cfg, step, best_val, log, extra=ckpt_extra, provenance=provenance)
            prune_checkpoints(os.path.join(cfg.out_dir, "checkpoints"), keep_last_checkpoints)
            _emit(status_cb, "checkpoint", step=step, best_val=best_val,
                  latest=os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"))

    # final eval + checkpoint
    metrics = estimate_loss(model, datasets, cfg, gen, ctx)
    save_checkpoint(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"),
                    model, opt, cfg, cfg.max_steps, best_val, log, extra=ckpt_extra, provenance=provenance)
    with open(os.path.join(cfg.out_dir, "logs", "train_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    total_time = time.time() - t0
    _emit(status_cb, "complete", step=cfg.max_steps, train_loss=metrics["train"],
          val_loss=metrics["val"], best_val=best_val, elapsed_seconds=total_time)
    return {
        "final_train_loss": metrics["train"],
        "final_val_loss": metrics["val"],
        "final_val_ppl": math.exp(metrics["val"]),
        "best_val_loss": best_val,
        "steps": cfg.max_steps,
        "start_step": start_step,
        "train_time_s": total_time,
        "tokens_seen": tokens_per_step * (cfg.max_steps - start_step),
        "log": log,
    }


class _nullcontext:
    def __enter__(self): return None
    def __exit__(self, *a): return False
