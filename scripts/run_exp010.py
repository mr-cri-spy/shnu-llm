#!/usr/bin/env python3
"""EXP-010 training session runner (registration: docs/experiments/EXP-010.md).

One call = one session: resume from --resume if given, train until max_steps or --wall-hours,
write checkpoints to <out>/checkpoints and a session report to <out>/session_<start>-<end>.json.

  python scripts/run_exp010.py --data <fineweb_shards dir> --out <dir> --wall-hours 1.0 [--resume ckpt]
  python scripts/run_exp010.py ... --smoke     # tiny model + tiny steps, CPU, for tests
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.shards import ShardedTokens  # noqa: E402
from shnu_llm.training import train  # noqa: E402
from shnu_llm.utils import set_seed  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))
ARCH_KEYS = ("vocab_size", "n_layers", "n_heads", "d_model", "block_size")
TRAIN_KEYS = ("batch_size", "grad_accum_steps", "max_steps", "lr", "min_lr_ratio", "warmup_steps",
              "weight_decay", "beta1", "beta2", "grad_clip", "dtype", "eval_interval", "eval_iters",
              "checkpoint_interval", "log_interval", "seed")


def build_cfg(out_dir: str, smoke: bool = False) -> ShnuConfig:
    kw = {k: EXP["model"][k] for k in ARCH_KEYS}
    kw.update({k: EXP["train"][k] for k in TRAIN_KEYS})
    kw.update(out_dir=out_dir, sample_interval=10 ** 9, name="SHNU-LLM", version="exp010")
    if smoke:
        kw.update(n_layers=1, n_heads=2, d_model=32, block_size=16, batch_size=1, grad_accum_steps=2,
                  max_steps=6, warmup_steps=2, eval_interval=3, eval_iters=2, checkpoint_interval=3,
                  log_interval=1, dtype="float32")
    return ShnuConfig(**kw)


def check_data(data_dir: str, smoke: bool) -> dict:
    m = json.load(open(os.path.join(data_dir, "manifest.json")))
    if not smoke:
        if m["meta"].get("revision") != EXP["data"]["dataset_revision"]:
            raise SystemExit("data manifest revision does not match configs/exp010.json")
        if m["meta"].get("tokenizer_sha256") != EXP["model"]["tokenizer_sha256"]:
            raise SystemExit("data was tokenized with a different tokenizer")
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall-hours", type=float, required=True)
    ap.add_argument("--resume")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-preload", action="store_true",
                    help="memory-map shards instead of loading them into RAM (default: preload)")
    a = ap.parse_args(argv)

    # Data-parallel when launched by torchrun (WORLD_SIZE > 1): one process per GPU. The global
    # batch stays at the registered 64 sequences; train() splits grad accumulation across ranks.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        import datetime
        import torch.distributed as tdist
        if a.device == "cuda":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        tdist.init_process_group("nccl" if a.device == "cuda" else "gloo",
                                 timeout=datetime.timedelta(minutes=60))

    cfg = build_cfg(a.out, a.smoke)
    check_data(a.data, a.smoke)
    set_seed(cfg.seed)  # registered seed; makes the step-0 weights reproducible and verifiable
    model = ShnuLM(cfg)
    n = sum(p.numel() for p in model.parameters())
    if not a.smoke and n != EXP["model"]["params_expected"]:
        raise SystemExit(f"param count {n} != registered {EXP['model']['params_expected']}")
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        for k in ARCH_KEYS + ("max_steps", "lr", "warmup_steps", "batch_size", "grad_accum_steps"):
            if ck["config"].get(k) != getattr(cfg, k):
                raise SystemExit(f"resume checkpoint differs from the registered recipe on {k!r}")
        del ck
    tl = time.time()
    ds = {s: ShardedTokens(a.data, s, cfg.block_size, a.device, preload=not a.no_preload) for s in ("train", "val")}
    load_s = round(time.time() - tl, 1)
    print(f"[data] {'preloaded' if not a.no_preload else 'memmapped'} in {load_s}s", flush=True)
    t0 = time.time()
    r = train(model, ds, cfg, a.device, resume_from=a.resume, verbose=True, keep_last_checkpoints=1,
              max_wall_seconds=a.wall_hours * 3600)
    end = r.get("step", r.get("steps"))
    if world > 1:
        import torch.distributed as tdist
        tdist.barrier()
        tdist.destroy_process_group()
        if rank != 0:
            return 0
    log = r["log"]
    report = {
        "experiment": "EXP-010", "smoke": a.smoke, "device": a.device, "world_size": world,
        "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
        "start_step": r["start_step"], "end_step": end, "max_steps": cfg.max_steps,
        "finished": "stopped" not in r, "wall_s": round(time.time() - t0, 1), "data_load_s": load_s,
        "preloaded": not a.no_preload,
        "train_time_s": round(r["train_time_s"], 1),
        "tokens_this_session": r["tokens_seen"],
        "tokens_per_second": round(r["tokens_seen"] / max(r["train_time_s"], 1e-9), 1),
        "last_eval": ({k: log[k][-1] for k in ("step", "train_loss", "val_loss") if log.get(k)} or None),
        "loss_scale_last": (log.get("loss_scale") or [None])[-1],
        "all_logged_losses_finite": all(math.isfinite(v) for k in ("train_loss", "val_loss") for v in log.get(k, [])),
    }
    if "final_val_loss" in r:
        report.update(final_train_loss=r["final_train_loss"], final_val_loss=r["final_val_loss"])
    path = os.path.join(a.out, f"session_{r['start_step']:06d}-{end:06d}.json")
    json.dump(report, open(path, "w"), indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
