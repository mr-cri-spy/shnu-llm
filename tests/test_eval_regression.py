"""CI eval-regression gate on a deterministic smoke model (see scripts/smoke_metrics.py).

Goldens in tests/golden/smoke_eval.json; tolerances stated there. A deliberately perturbed
model must FAIL the gate, proving the gate can actually trip.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
from smoke_metrics import GOLDEN, smoke_metrics, smoke_model


def within(m, g):
    t = g["tolerance"]
    return (abs(m["val_loss"] - g["val_loss"]) <= t["val_loss"] and
            abs(m["repeated_ngram_frac"] - g["repeated_ngram_frac"]) <= t["repeated_ngram_frac"])


def test_smoke_metrics_match_golden():
    g = json.load(open(GOLDEN))
    m = smoke_metrics()
    assert within(m, g), f"eval regression: got {m}, golden {g}"


def test_gate_trips_on_perturbed_model():
    g = json.load(open(GOLDEN))
    model, cfg = smoke_model()
    torch.manual_seed(99)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    assert not within(smoke_metrics(model, cfg), g)


def test_gate_is_deterministic():
    assert smoke_metrics() == smoke_metrics()
