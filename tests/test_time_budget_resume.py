"""train(max_wall_seconds=...) stops cleanly with a resumable checkpoint; resume finishes the run."""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.data import PackedDataset  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.training import train  # noqa: E402


def setup(tmp):
    cfg = ShnuConfig(vocab_size=64, n_layers=1, n_heads=2, d_model=32, block_size=16, batch_size=4,
                     max_steps=12, warmup_steps=2, eval_interval=5, eval_iters=2, checkpoint_interval=5,
                     log_interval=100, sample_interval=10 ** 6, out_dir=str(tmp), dtype="float32")
    ids = np.random.RandomState(0).randint(0, 64, 4000)
    ds = {"train": PackedDataset(ids[:3000], 16, "cpu"), "val": PackedDataset(ids[3000:], 16, "cpu")}
    return cfg, ds


def test_stop_then_resume(tmp_path):
    cfg, ds = setup(tmp_path)
    torch.manual_seed(0)
    r1 = train(ShnuLM(cfg), ds, cfg, "cpu", verbose=False, max_wall_seconds=0.0)
    assert r1["stopped"] == "time_budget" and r1["step"] == 1
    latest = os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt")
    assert torch.load(latest, weights_only=False)["step"] == 1
    r2 = train(ShnuLM(cfg), ds, cfg, "cpu", verbose=False, resume_from=latest)
    assert "stopped" not in r2 and r2["start_step"] == 1 and r2["steps"] == 12
    assert np.isfinite(r2["final_val_loss"])


def test_no_budget_unchanged(tmp_path):
    cfg, ds = setup(tmp_path)
    r = train(ShnuLM(cfg), ds, cfg, "cpu", verbose=False)
    assert "stopped" not in r and r["start_step"] == 0
