"""LLM-JEPA auxiliary loss (EXP-011): views, embeddings, loss and gradients."""
import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm import jepa  # noqa: E402
from shnu_llm.tokenizer import train_tokenizer, load_tokenizer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
CONV = [{"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "Paris is the capital of France."}]


@pytest.fixture()
def tok(tmp_path):
    p = str(tmp_path / "tok.json")
    texts = [m["content"] for m in CONV] * 20 + ["### User:\n### Assistant:\n### System:\n"] * 5
    train_tokenizer(iter(texts), 300, p)
    return load_tokenizer(p)


def model(vocab=300, block=64, seed=0):
    torch.manual_seed(seed)
    return S.ShnuLM(S.ShnuConfig(vocab_size=vocab, n_layers=2, n_heads=4, d_model=32, block_size=block))


def test_hidden_states_match_forward_logits():
    m = model().eval()
    x = torch.randint(0, 300, (2, 10))
    logits, _ = m(x)
    assert torch.allclose(m.lm_head(m.hidden_states(x)), logits, atol=1e-6)


def test_views_structure(tok):
    text, code = jepa.view_ids(tok, CONV, k=2, block_size=64)
    pred, bos, eos = tok.token_to_id("<unk>"), tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    assert text[0] == bos and text[-2:] == [pred, pred] and pred not in text[:-2]
    assert code[0] == bos and code[-1] == eos
    assert tok.decode(code[1:-1]).strip() == CONV[1]["content"]
    t0, _ = jepa.view_ids(tok, CONV, k=0, block_size=64)
    assert t0 == text[:-2]


def test_views_reject_bad_input(tok):
    with pytest.raises(ValueError):
        jepa.view_ids(tok, CONV[:1] + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}], 1, 64)
    with pytest.raises(ValueError):
        jepa.view_ids(tok, CONV, k=1, block_size=4)
    with pytest.raises(ValueError):
        jepa.view_ids(tok, CONV, k=-1, block_size=64)


def test_last_token_embedding_ignores_right_padding():
    m = model().eval()
    a = [5, 6, 7, 8]
    x, n = jepa.pad_views([a, [9, 10, 11, 12, 13, 14]], pad_id=0)
    e = jepa.last_token_embedding(m, x, n)
    alone = m.hidden_states(torch.tensor([a]))[0, -1]
    assert torch.allclose(e[0], alone, atol=1e-5)


def test_loss_range_zero_on_identical_views_and_grads_flow():
    m = model()
    x, n = jepa.pad_views([[1, 2, 3], [4, 5]], pad_id=0)
    same = jepa.jepa_loss(m, x, n, x, n)
    assert abs(same.item()) < 1e-5
    y, ny = jepa.pad_views([[7, 8, 9, 10], [11]], pad_id=0)
    loss = jepa.jepa_loss(m, x, n, y, ny)
    assert 0.0 <= loss.item() <= 2.0
    loss.backward()
    assert m.tok_emb.weight.grad is not None and m.tok_emb.weight.grad.abs().sum() > 0


def test_exp011_registration_consistent():
    cfg = json.load(open(os.path.join(ROOT, "configs", "exp011.json")))
    assert cfg["experiment"]["id"] == "EXP-011"
    assert len(cfg["experiment"]["changed_variables"]) == 1
    a, b = cfg["arms"]["A_control"], cfg["arms"]["B_jepa"]
    assert a["jepa_lambda"] == 0 and b["jepa_lambda"] > 0
    assert {k: v for k, v in a.items() if not k.startswith("jepa")} == \
           {k: v for k, v in b.items() if not k.startswith("jepa")}
    assert len(cfg["train"]["seeds"]) == cfg["gates"]["G1_min_seed_wins"]
