"""EXP-011 SFT loop on a tiny CPU model: exclusion, schedule, ordering, both arms end to end."""
import copy
import json
import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer, train_tokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONVS = [
    {"id": "a", "messages": [{"role": "user", "content": "What is the capital of France?"},
                             {"role": "assistant", "content": "Paris is the capital of France."}]},
    {"id": "b", "messages": [{"role": "user", "content": "Name a red fruit."},
                             {"role": "assistant", "content": "An apple is a red fruit."}]},
    {"id": "c", "messages": [{"role": "user", "content": "Say hello."},
                             {"role": "assistant", "content": "Hello there, friend."}]},
    {"id": "long", "messages": [{"role": "user", "content": "word " * 200},
                                {"role": "assistant", "content": "ok"}]},
]


@pytest.fixture()
def tok_path(tmp_path):
    p = str(tmp_path / "tok.json")
    texts = [m["content"] for c in CONVS for m in c["messages"]] * 20 + ["### User:\n### Assistant:\n"] * 5
    train_tokenizer(iter(texts), 300, p)
    return p


def tiny(seed=0):
    torch.manual_seed(seed)
    return S.ShnuLM(S.ShnuConfig(vocab_size=300, n_layers=2, n_heads=4, d_model=32, block_size=64, dropout=0.0))


KW = dict(epochs=2, batch=2, lr=1e-3, warmup=1, min_ratio=0.1, weight_decay=0.1, betas=(0.9, 0.95),
          clip=1.0, seed=1337)


def test_exclusion_is_arm_independent(tok_path):
    tok = load_tokenizer(tok_path)
    ex, excluded = sft_exp.prepare_examples(tok, CONVS, block_size=64)
    assert excluded == ["long"] and [e["id"] for e in ex] == ["a", "b", "c"]


def test_lr_schedule_and_orders():
    assert sft_exp.lr_at(0, 10, 1.0, 2, 0.1) == 0.5
    assert abs(sft_exp.lr_at(2, 10, 1.0, 2, 0.1) - 1.0) < 1e-9
    assert abs(sft_exp.lr_at(10, 10, 1.0, 2, 0.1) - 0.1) < 1e-9
    assert sft_exp.epoch_orders(5, 2, 7) == sft_exp.epoch_orders(5, 2, 7)
    assert sft_exp.epoch_orders(5, 2, 7) != sft_exp.epoch_orders(5, 2, 8)


def test_both_arms_train_and_eval(tok_path):
    tok = load_tokenizer(tok_path)
    ex, _ = sft_exp.prepare_examples(tok, CONVS, block_size=64)
    pad, pred = tok.token_to_id("<pad>"), tok.token_to_id("<unk>")
    base = tiny()
    before = sft_exp.val_loss(base, ex, pad)
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    la = sft_exp.train_arm(a, ex, jepa_lambda=0.0, jepa_k=0, pad_id=pad, pred_id=pred, **KW)
    lb = sft_exp.train_arm(b, ex, jepa_lambda=1.0, jepa_k=1, pad_id=pad, pred_id=pred, **KW)
    assert la["steps"] == lb["steps"] == 4
    assert all(v == 0 for v in la["jepa"]) and all(v > 0 for v in lb["jepa"])
    assert la["ce"][0] == lb["ce"][0]  # same data order and init -> identical first CE
    assert sft_exp.val_loss(a, ex, pad) < before
    d = sft_exp.jepa_distance(b, ex, pad)
    assert 0.0 <= d <= 2.0
    rep, samples = sft_exp.repetition(a, tok, ex, max_new=8, keep=2)
    assert 0.0 <= rep <= 1.0 and len(samples) == 2


def test_cli_end_to_end(tmp_path, tok_path):
    m = tiny()
    base = str(tmp_path / "base.pt")
    torch.save({"model": m.state_dict(), "config": m.cfg.__dict__}, base)
    data = tmp_path / "data"
    data.mkdir()
    for split in ("train", "val"):
        (data / f"{split}.jsonl").write_text("\n".join(json.dumps(c) for c in CONVS))
    exp = json.load(open(os.path.join(ROOT, "configs", "exp011.json")))
    exp["data"]["block_size"] = 64
    exp["train"].update(epochs=1, batch_conversations=2, dtype="float32")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import run_exp011
    args = run_exp011.argparse.Namespace(base=base, tokenizer=tok_path, data=str(data), arm="B_jepa",
                                         seed=1337, out=str(tmp_path / "out"), device="cpu", samples=1)
    res = run_exp011.run(args, exp)
    assert res["excluded_val"] == ["long"] and res["steps"] == 2 and len(res["base_sha256"]) == 64
    assert os.path.isfile(tmp_path / "out" / "B_jepa_s1337.pt")
    with pytest.raises(SystemExit):
        run_exp011.run(run_exp011.argparse.Namespace(**{**vars(args), "seed": 1}), exp)
