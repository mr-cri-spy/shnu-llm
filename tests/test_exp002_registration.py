"""EXP-002 registration integrity: doc and config agree; thresholds pinned; runner works (smoke)."""
import json
import os
import sys

import torch

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import shnu_llm as S
import run_exp002

CFG = json.load(open(os.path.join(ROOT, "configs/exp002.json")))
DOC = open(os.path.join(ROOT, "docs/experiments/EXP-002.md")).read()


def test_threshold_pinned_and_derived():
    assert CFG["gates"]["repetition_limit"] == 0.10593
    assert abs(1.1 * 0.0963 - 0.10593) < 1e-9
    assert "0.10593" in DOC and "0.0963" in DOC and "0.5956" in DOC


def test_doc_lists_every_setting_and_gate():
    assert [s["id"] for s in CFG["settings"]] == ["S0", "S1", "S2", "S3", "S4"]
    for g in ["G0", "G1", "G2", "G3"]:
        assert g in DOC
    assert CFG["experiment"]["changed_variables"] == ["decoding_controls"]


def test_runner_smoke(tmp_path):
    torch.manual_seed(0)
    cfg = S.ShnuConfig(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=32)
    model = S.ShnuLM(cfg).eval()

    class Tok:
        def encode(self, t):
            class E: ids = [ord(c) % 64 for c in t][:8] or [1]
            return E
        def decode(self, ids): return " ".join(map(str, ids))

    res = run_exp002.run_grid(model, Tok(), cfg, "cpu", ["ab", "cd"], 12, None, CFG["settings"])
    assert [r["id"] for r in res] == ["S0", "S1", "S2", "S3", "S4"]
    assert all(0.0 <= r["mean_repeated_ngram_frac"] <= 1.0 for r in res)
