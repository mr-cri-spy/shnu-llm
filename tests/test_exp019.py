"""EXP-019: DPO helpers (last-turn labels, pair building, loss direction), UF filter, runner smoke, kernel."""
import hashlib
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import dpo as D  # noqa: E402
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.sft import IGNORE_INDEX  # noqa: E402
from test_exp016 import TEXTS, _tool_conv, load, tok  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp019.json")))


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    e16 = json.load(open(os.path.join(ROOT, "configs", "exp016.json")))
    assert EXP["gates"]["repetition_max"] == e16["gates"]["G2_repetition_max"]
    assert EXP["gates"]["content_word_rep_max"] == e16["gates"]["G3_eosbanned_max"]
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("0.10593", "0.5977", "0.6", "0.05", "0.9", "2283", "834,357"):
        assert x in doc


def test_last_turn_only():
    I = IGNORE_INDEX
    assert D.last_turn_only([I, 5, 6, I, I, 7, 8, I]) == [I, I, I, I, I, 7, 8, I]
    with pytest.raises(ValueError):
        D.last_turn_only([I, I])


def test_pair_example_scores_only_final_reply(tok):
    t, _ = tok
    prompt = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"},
              {"role": "user", "content": "The weather"}]
    p = D.pair_example(t, prompt, "It is sunny and warm today.", "sunny sunny sunny", 256)
    c_lab = [x for x in p["c"][1] if x != IGNORE_INDEX]
    assert "sunny and warm" in t.decode(c_lab) and "help" not in t.decode(c_lab)
    with pytest.raises(ValueError):
        D.pair_example(t, prompt, "same", "same", 256)


def test_dpo_moves_margin_up(tok):
    t, _ = tok
    torch.manual_seed(0)
    m = ShnuLM(ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=256))
    pad = t.token_to_id("<pad>")
    prompt = [{"role": "user", "content": "The weather"}]
    ex = [D.pair_example(t, prompt, "It is sunny and warm today.", "Hello there, how can I help you?", 256, i)
          for i in range(4)]
    D.reference_logps(m, ex, pad)
    assert all(abs(x) < 1e-4 for x in D.margins(m, ex, pad))       # margin 0 against itself
    log = D.train_dpo(m, ex, beta=0.5, nll_alpha=0.0, epochs=8, batch=2, lr=3e-3, warmup=1, min_ratio=1.0,
                      weight_decay=0.0, betas=(0.9, 0.95), clip=1.0, seed=0, pad_id=pad)
    assert log["steps"] == 16 and all(v == v for v in log["loss"])
    assert all(x > 0 for x in D.margins(m, ex, pad))


def test_uf_pair_filter():
    P = load("prep19", "scripts/prepare_dpo_exp019.py")
    u = {"role": "user", "content": "q"}
    row = {"chosen": [u, {"role": "assistant", "content": "good"}], "rejected": [u, {"role": "assistant", "content": "bad"}],
           "score_chosen": 8.0, "score_rejected": 3.0}
    assert P.uf_pair(row) == ([u], "good", "bad")
    assert P.uf_pair(dict(row, score_rejected=8.0)) is None
    assert P.uf_pair(dict(row, rejected=[{"role": "user", "content": "other"}, {"role": "assistant", "content": "x"}])) is None


def _smoke_inputs(tmp_path, tok, n_uf=4):
    """Tiny SFT checkpoint, FineWeb shards, SFT and UltraFeedback files; returns (argv, ckpt, sha256)."""
    t, tpath = tok
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=256)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 1}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    fw = tmp_path / "fw"
    w = {s: SH.ShardWriter(str(fw), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": x} for i, x in enumerate(TEXTS)],
                          lambda ts: [e.ids for e in t.encode_batch(ts)], t.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(fw), {s: w[s].close() for s in w}, t.token_to_id("<eos>"), {})
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    rows = [{"id": f"c{i}", "source": "dolly", "messages": chat} for i in range(4)] + \
           [{"id": f"g{i}", "source": "glaive", "messages": _tool_conv()} for i in range(3)]
    for sp in ("train", "val"):
        (sft / f"{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    dpo = tmp_path / "dpo"
    dpo.mkdir()
    uf = [{"id": f"u{i}", "prompt": [{"role": "user", "content": "The weather"}],
           "chosen": "It is sunny and warm today.", "rejected": "Hello there"} for i in range(n_uf)]
    for sp in ("train", "test"):
        (dpo / f"uf_{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in uf))
    argv = ["--sft-ckpt", ck, "--tokenizer", tpath, "--sft", str(sft), "--dpo", str(dpo), "--fineweb", str(fw),
            "--out", str(tmp_path / "out"), "--windows", "3", "--device", "cpu", "--smoke"]
    return argv, ck, before


def test_runner_smoke_keeps_sft(tmp_path, tok):
    R = load("run019", "scripts/run_exp019.py")
    argv, ck, before = _smoke_inputs(tmp_path, tok)
    R.main(argv)
    out = tmp_path / "out"
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before
    r = json.load(open(out / "exp019_result.json"))
    assert r["pairs"]["uf_train"] == 4 and r["pairs"]["train"] >= 4
    assert set(r["eval"]) == {"plain", "routed_1.2"}
    assert set(r["verdict"]) == {"G0", "G1", "G2", "G3", "G4", "G5", "PASS"} and r["verdict"]["G0"] is False  # < 2000 pairs
    saved = torch.load(out / "exp019_dpo.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["version"] == "exp019-dpo" and saved["exp019"]["sft_sha256"] == before


def test_kernel_build(tmp_path):
    mkd = load("mkd19", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp019_kernel.py"), "a" * 40, "someone", "shnu-exp019",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('{REPO}/scripts/prepare_dpo_exp019.py')
            < src.index('{REPO}/scripts/run_exp019.py'))
