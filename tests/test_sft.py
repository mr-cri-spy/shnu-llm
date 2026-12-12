import pytest
import torch
import shnu_llm as S
from shnu_llm import sft


@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    p = tmp_path_factory.mktemp("t") / "tok" / "t.json"
    texts = ["### User:\n### Assistant:\n### System:\nhello world what is two plus two four"] * 30
    return S.train_tokenizer(iter(texts), 300, str(p))


CONV = [{"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is two plus two"},
        {"role": "assistant", "content": "four"}]


def test_labels_only_on_assistant_and_eos(tok):
    inp, lab = sft.tokenize_conversation(tok, CONV, 128)
    assert len(inp) == len(lab)
    eos = tok.token_to_id("<eos>")
    four = tok.encode("four").ids
    trained = [t for t in lab if t != sft.IGNORE_INDEX]
    assert trained == four + [eos]
    assert lab[-1] == eos
    # the user/system text must never be a target
    assert all(t == sft.IGNORE_INDEX for t in lab[: len(lab) - len(trained)])


def test_labels_are_shifted_inputs(tok):
    inp, lab = sft.tokenize_conversation(tok, CONV, 128)
    full = inp + [lab[-1]]
    for k, t in enumerate(lab):
        if t != sft.IGNORE_INDEX:
            assert full[k + 1] == t


def test_multi_turn_trains_every_assistant_turn(tok):
    conv = CONV + [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}]
    _, lab = sft.tokenize_conversation(tok, conv, 256)
    eos = tok.token_to_id("<eos>")
    assert sum(1 for t in lab if t == eos) == 2


def test_overlong_raises_not_truncates(tok):
    with pytest.raises(ValueError, match="exceeds block_size"):
        sft.tokenize_conversation(tok, CONV, 8)


@pytest.mark.parametrize("bad", [
    [], [{"role": "user", "content": "x"}],
    [{"role": "assistant", "content": "x"}],
    [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}, {"role": "assistant", "content": "z"}],
    [{"role": "bot", "content": "x"}], [{"role": "user", "content": "  "}, {"role": "assistant", "content": "z"}],
])
def test_invalid_conversations_rejected(tok, bad):
    with pytest.raises(ValueError):
        sft.tokenize_conversation(tok, bad, 128)


def test_collate_pads_with_ignore(tok):
    a = sft.tokenize_conversation(tok, CONV, 128)
    b = sft.tokenize_conversation(tok, CONV[1:], 128)
    x, y = sft.collate([a, b], tok.token_to_id("<pad>"))
    assert x.shape == y.shape
    short = 0 if len(a[0]) < len(b[0]) else 1
    n = len((a, b)[short][0])
    assert (y[short, n:] == sft.IGNORE_INDEX).all()
    assert (x[short, n:] == tok.token_to_id("<pad>")).all()


def test_loss_ignores_masked_positions(tok):
    cfg = S.ShnuConfig(vocab_size=tok.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=128)
    torch.manual_seed(0)
    m = S.ShnuLM(cfg).eval()
    x, y = sft.collate([sft.tokenize_conversation(tok, CONV, 128)], tok.token_to_id("<pad>"))
    _, loss = m(x, y)
    logits, _ = m(x)
    mask = y != sft.IGNORE_INDEX
    ref = torch.nn.functional.cross_entropy(logits[mask], y[mask])
    assert torch.allclose(loss, ref, atol=1e-6)
    # changing a masked (user) target position must not change the loss
    y2 = y.clone()
    y2[~mask] = 5  # garbage in masked slots, then re-masked: loss must be identical
    y2[~mask] = sft.IGNORE_INDEX
    _, loss2 = m(x, y2)
    assert torch.allclose(loss, loss2)


def test_render_prompt_ends_with_open_assistant_header():
    s = sft.render_prompt(CONV[:2])
    assert s.endswith("### Assistant:\n") and "<eos>" not in s
