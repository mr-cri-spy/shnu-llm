"""EXP-012 scorer end to end on tiny CPU checkpoints, plus the gate arithmetic."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_exp012  # noqa: E402
import shnu_llm as S  # noqa: E402
from shnu_llm.tokenizer import train_tokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
EXP = json.load(open(os.path.join(ROOT, "configs", "exp012.json")))


def conv(i, q, a):
    return {"id": str(i), "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


VAL = [conv(0, "What is the capital of France?", "Paris is the capital of France."),
       conv(1, "Name a red fruit.", "An apple is a red fruit."),
       conv(2, "Say hello.", "Hello there, friend.")]
TRAIN = [conv(10, "Count to three.", "One, two, three."), conv(11, "Name a colour.", "Blue.")]


@pytest.fixture()
def setup(tmp_path):
    tok = str(tmp_path / "tok.json")
    texts = [m["content"] for c in VAL + TRAIN for m in c["messages"]] * 20 + ["### User:\n### Assistant:\n"] * 5
    train_tokenizer(iter(texts), 300, tok)
    data = tmp_path / "data"
    data.mkdir()
    for name, rows in (("val", VAL), ("train", TRAIN)):
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    runs = tmp_path / "runs"
    runs.mkdir()
    for i, arm in enumerate(run_exp012.ARMS):
        for seed in EXP["seeds"]:
            torch.manual_seed(seed + 100 * i)
            cfg = S.ShnuConfig(vocab_size=300, n_layers=2, n_heads=4, d_model=32, block_size=128, dropout=0.0)
            torch.save({"model": S.ShnuLM(cfg).state_dict(), "config": cfg.__dict__}, runs / f"{arm}_s{seed}.pt")
    return tok, str(data), str(runs), tmp_path


def test_scores_all_six_and_writes_gates(setup):
    tok, data, runs, tmp = setup
    out = str(tmp / "res" / "r.json")
    res = run_exp012.main(["--runs", runs, "--tokenizer", tok, "--data", data, "--out", out, "--device", "cpu"])
    assert json.load(open(out))["gates"] == res["gates"]
    assert len(res["runs"]) == 6 and res["n_queries"] == 3 and res["n_train_distractors"] == 2
    for r in res["runs"].values():
        assert r["embeddings_finite"] and len(r["sha256"]) == 64
        assert r["val_pool"]["n_keys"] == 3 and r["large_pool"]["n_keys"] == 5
        assert 0 <= r["val_pool"]["top1"] <= 1
    assert "examples" in res["runs"]["B_jepa_s1337"] and "examples" not in res["runs"]["B_jepa_s1338"]
    assert res["gates"]["G0"] is True
    assert set(res["gates"]) >= {"G0", "G1", "G2", "PASS"}


def test_missing_checkpoint_fails_g0(setup):
    tok, data, runs, tmp = setup
    os.remove(os.path.join(runs, "A_control_s1339.pt"))
    with pytest.raises(SystemExit, match="missing checkpoint"):
        run_exp012.main(["--runs", runs, "--tokenizer", tok, "--data", data, "--out", str(tmp / "r.json")])


def fake(a, b, tfidf):
    runs = {}
    for s, x, y in zip(EXP["seeds"], a, b):
        runs[f"A_control_s{s}"] = {"val_pool": {"top1": x}, "embeddings_finite": True}
        runs[f"B_jepa_s{s}"] = {"val_pool": {"top1": y}, "embeddings_finite": True}
    return {"runs": runs, "tfidf": {"val_pool": {"top1": tfidf}}, "identical_query_key_set": True}


def test_gate_arithmetic():
    g = run_exp012.gates(fake([0.2, 0.2, 0.2], [0.35, 0.31, 0.33], 0.25), EXP)
    assert g["G1"] and g["G2"] and g["PASS"] and g["seed_wins_B"] == 3
    g = run_exp012.gates(fake([0.2, 0.2, 0.2], [0.5, 0.5, 0.19], 0.1), EXP)  # big mean gain, one seed loses
    assert not g["G1"] and g["G2"] and not g["PASS"]
    g = run_exp012.gates(fake([0.2, 0.2, 0.2], [0.35, 0.35, 0.35], 0.32), EXP)  # beats A, not TF-IDF + 0.05
    assert g["G1"] and not g["G2"] and not g["PASS"]
