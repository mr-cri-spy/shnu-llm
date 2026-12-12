import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from run_exp005 import EXP, lr_at


def test_schedule_shape():
    ft = EXP["finetune"]
    assert lr_at(1, ft) == ft["lr_peak"] / ft["warmup_steps"]
    assert abs(lr_at(ft["warmup_steps"], ft) - ft["lr_peak"]) < 1e-12
    assert abs(lr_at(ft["steps"], ft) - ft["lr_min"]) < 1e-12
    vals = [lr_at(s, ft) for s in range(ft["warmup_steps"], ft["steps"] + 1)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))          # monotone decay after warmup


def test_config_matches_registration():
    ft = EXP["finetune"]
    assert ft["steps"] * ft["batch_size"] * ft["block_size"] == ft["tokens_per_arm"] == 16384000
    assert EXP["arms"] == {"control": {"alpha": 0.0}, "ul": {"alpha": 1.0}}
