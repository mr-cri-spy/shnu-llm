#!/usr/bin/env python3
"""EXP-015 training session runner, one arm per call (registration: docs/experiments/EXP-015.md).

  python scripts/run_exp015.py --arm A --data <fineweb_shards> --out <dir> --wall-hours 4
  python scripts/run_exp015.py --arm B --teacher <exp010 checkpoint_latest.pt> --data ... --out ...
  ... --smoke     # tiny student and teacher, CPU, for tests

Both arms build the student from the same seed and draw the same batch stream; only the train loss
differs (configs/exp015.json "arms"). Writes <out>/checkpoints and <out>/session_<start>-<end>.json.
"""
from __future__ import annotations

import argparse
import hashlib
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

EXP = json.load(open(os.path.join(ROOT, "configs", "exp015.json")))
ARCH_KEYS = ("vocab_size", "n_layers", "n_heads", "d_model", "block_size")
TRAIN_KEYS = ("batch_size", "grad_accum_steps", "max_steps", "lr", "min_lr_ratio", "warmup_steps",
              "weight_decay", "beta1", "beta2", "grad_clip", "dtype", "eval_interval", "eval_iters",
              "checkpoint_interval", "log_interval", "seed")
SMOKE = dict(n_layers=1, n_heads=2, d_model=32, block_size=16, batch_size=1, grad_accum_steps=2,
             max_steps=6, warmup_steps=2, eval_interval=3, eval_iters=2, checkpoint_interval=3,
             log_interval=1, dtype="float32")


def build_cfg(out_dir: str, arm: str, smoke: bool = False) -> ShnuConfig:
    kw = {k: EXP["model"][k] for k in ARCH_KEYS}
    kw.update({k: EXP["train"][k] for k in TRAIN_KEYS})
    kw.update(out_dir=out_dir, sample_interval=10 ** 9, name="SHNU-LLM", version=f"exp015-{arm}")
    if smoke:
        kw.update(SMOKE)
    return ShnuConfig(**kw)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_teacher(path: str, student_cfg: ShnuConfig, smoke: bool):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["config"]
    tcfg = ShnuConfig(**{k: v for k, v in c.items() if k in ShnuConfig.__dataclass_fields__})
    if tcfg.vocab_size != student_cfg.vocab_size:
        raise SystemExit("teacher and student vocabularies differ")
    if tcfg.block_size < student_cfg.block_size:
        raise SystemExit("teacher block_size is shorter than the student's")
    if not smoke and ck.get("step") != EXP["teacher"]["required_step"]:
        raise SystemExit(f"teacher checkpoint is at step {ck.get('step')}, "
                         f"registration requires {EXP['teacher']['required_step']}")
    t = ShnuLM(tcfg)
    t.load_state_dict(ck["model"])
    t.eval()
    return t, {"path": path, "sha256": sha256(path), "step": ck.get("step"),
               "params": sum(p.numel() for p in t.parameters())}


def check_data(data_dir: str, smoke: bool) -> None:
    m = json.load(open(os.path.join(data_dir, "manifest.json")))
    if not smoke:
        if m["meta"].get("revision") != EXP["data"]["dataset_revision"]:
            raise SystemExit("data manifest revision does not match configs/exp015.json")
        if m["meta"].get("tokenizer_sha256") != EXP["model"]["tokenizer_sha256"]:
            raise SystemExit("data was tokenized with a different tokenizer")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(EXP["arms"]))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall-hours", type=float, required=True)
    ap.add_argument("--teacher")
    ap.add_argument("--resume")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    arm = EXP["arms"][a.arm]
    if arm["teacher"] and not a.teacher:
        raise SystemExit(f"arm {a.arm} needs --teacher")
    if not arm["teacher"] and a.teacher:
        raise SystemExit(f"arm {a.arm} is the control and takes no teacher")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        import datetime
        import torch.distributed as tdist
        if a.device == "cuda":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
        tdist.init_process_group("nccl" if a.device == "cuda" else "gloo",
                                 timeout=datetime.timedelta(minutes=60))

    cfg = build_cfg(a.out, a.arm, a.smoke)
    check_data(a.data, a.smoke)
    teacher, tinfo = (load_teacher(a.teacher, cfg, a.smoke) if arm["teacher"] else (None, None))
    set_seed(cfg.seed)          # same step-0 student weights in both arms
    model = ShnuLM(cfg)
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        for k in ARCH_KEYS + ("max_steps", "lr", "warmup_steps", "batch_size", "grad_accum_steps"):
            if ck["config"].get(k) != getattr(cfg, k):
                raise SystemExit(f"resume checkpoint differs from the registered recipe on {k!r}")
        if ck["config"].get("version") != cfg.version:
            raise SystemExit("resume checkpoint belongs to the other arm")
        del ck
    ds = {s: ShardedTokens(a.data, s, cfg.block_size, a.device, preload=True) for s in ("train", "val")}
    t0 = time.time()
    r = train(model, ds, cfg, a.device, resume_from=a.resume, verbose=True, keep_last_checkpoints=1,
              max_wall_seconds=a.wall_hours * 3600, teacher=teacher,
              distill_alpha=arm["distill_alpha"], distill_temperature=arm["distill_temperature"])
    end = r.get("step", r.get("steps"))
    if world > 1:
        import torch.distributed as tdist
        tdist.barrier()
        tdist.destroy_process_group()
        if rank != 0:
            return 0
    log = r["log"]
    report = {
        "experiment": "EXP-015", "arm": a.arm, "arm_spec": arm, "teacher": tinfo, "smoke": a.smoke,
        "device": a.device, "world_size": world,
        "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None,
        "student_params": sum(p.numel() for p in model.parameters()),
        "start_step": r["start_step"], "end_step": end, "max_steps": cfg.max_steps,
        "finished": "stopped" not in r, "wall_s": round(time.time() - t0, 1),
        "train_time_s": round(r["train_time_s"], 1), "tokens_this_session": r["tokens_seen"],
        "tokens_per_second": round(r["tokens_seen"] / max(r["train_time_s"], 1e-9), 1),
        "last_eval": ({k: log[k][-1] for k in ("step", "train_loss", "val_loss") if log.get(k)} or None),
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
