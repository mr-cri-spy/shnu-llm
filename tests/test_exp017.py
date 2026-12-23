"""EXP-017: registration, decoding no-op parity, runner smoke (weights untouched), kernel build."""
import hashlib
import importlib.util
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from test_exp016 import TEXTS, _tool_conv, load, tok  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp017.json")))


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert [s["id"] for s in EXP["settings"]] == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert (EXP["settings"][0]["repetition_penalty"], EXP["settings"][0]["no_repeat_ngram_size"]) == (1.0, 0)
    assert all(s["no_repeat_ngram_size"] != 3 for s in EXP["settings"])     # 3-gram ban is tautological (EXP-002)
    e16 = json.load(open(os.path.join(ROOT, "configs", "exp016.json")))
    assert EXP["gates"]["repetition_max"] == e16["gates"]["G2_repetition_max"] == e16["gates"]["G4_chat_repetition_max"]
    assert EXP["gates"]["content_word_rep_max"] == e16["gates"]["G3_eosbanned_max"]
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("0.10593", "0.5977", "0.2814", "0.4792", "0.2559", "0.965", "2283", "834,357"):
        assert x in doc


def test_empty_decoding_is_plain_greedy(tok):
    t, _ = tok
    R16 = load("run016b", "scripts/run_exp016.py")
    torch.manual_seed(0)
    m = ShnuLM(ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=256))
    msgs = _tool_conv()[:2]
    a = R16._greedy(m, t, msgs, 12, "cpu")
    b = R16._greedy(m, t, msgs, 12, "cpu", {"repetition_penalty": 1.0, "no_repeat_ngram_size": 0})
    assert a == b


def test_runner_smoke_keeps_weights(tmp_path, tok):
    t, tpath = tok
    R = load("run017", "scripts/run_exp017.py")
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=256)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 1}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    rows = [{"id": f"c{i}", "source": "dolly", "messages": chat} for i in range(3)] + \
           [{"id": f"g{i}", "source": "glaive", "messages": _tool_conv()} for i in range(2)]
    (sft / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "out"
    R.EXP["frozen"].update(max_new_tokens=6, tool_max_new_tokens=6)
    R.main(["--sft-ckpt", ck, "--tokenizer", tpath, "--sft", str(sft), "--out", str(out), "--device", "cpu", "--smoke"])
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before
    r = json.load(open(out / "exp017_result.json"))
    assert list(r["settings"]) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert r["settings"]["S2"]["decoding"] == {"repetition_penalty": 1.2, "no_repeat_ngram_size": 0}
    assert r["verdict"]["G_weights"] is True and set(r["verdict"]) == {"G0", "G_weights", "selected", "PASS"}
    assert r["settings"]["S0"]["chat"]["n"] == 3 and r["settings"]["S0"]["tools"]["n_call_cases"] == 2


def test_kernel_build(tmp_path):
    mkd = load("mkd17", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp017_kernel.py"), "e" * 40, "someone", "shnu-exp017",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('{REPO}/scripts/prepare_sft_exp016.py')
            < src.index('{REPO}/scripts/run_exp017.py'))
