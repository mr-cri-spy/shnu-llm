import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from estimate_compute import estimate


def test_matches_roadmap_125m():
    e = estimate(125_000_000, 2.5e9, 8731.8)
    assert abs(e["tokens_per_s"] - 2367) < 2
    assert 292 < e["t4_hours"] < 295          # ROADMAP: ~293 T4-h
    assert 9.7 < e["weeks_of_free_quota"] < 9.9


def test_pilot_sensitivity():
    assert 257 < estimate(125_000_000, 2.5e9, 9940.6)["t4_hours"] < 259   # ROADMAP: ~258


def test_identity_at_base_params():
    assert estimate(33_890_816, 1e6, 1000.0)["tokens_per_s"] == 1000.0
