"""EXP-006 registration integrity: doc and config agree; thresholds pinned before any run."""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")
CFG = json.load(open(os.path.join(ROOT, "configs/exp006.json")))
DOC = open(os.path.join(ROOT, "docs/experiments/EXP-006.md")).read()


def test_thresholds_pinned_and_derived():
    n = CFG["gates"]["numeric"]
    assert n == {"bpb_max": 1.040343, "repetition_max": 0.10593, "eosbanned_max": 0.6562}
    assert abs(1.1 * 0.0963 - n["repetition_max"]) < 1e-9
    assert abs(0.95 * 0.6907 - n["eosbanned_max"]) < 1e-4
    for s in ("1.040343", "0.10593", "0.6562", "0.0963", "0.6907"):
        assert s in DOC


def test_single_variable_and_status():
    assert CFG["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(CFG["experiment"]["changed_variables"]) == 1
    assert CFG["arms"]["candidate"]["alpha"] == 0.0
    for g in ("G0", "G1", "G2", "G3"):
        assert g in DOC


def test_recipe_matches_exp005_except_seed():
    e5 = json.load(open(os.path.join(ROOT, "configs/exp005.json")))
    a, b = dict(CFG["finetune"]), dict(e5["finetune"])
    assert a.pop("seed") == 2026 and b.pop("seed") == 1337
    assert a == b
