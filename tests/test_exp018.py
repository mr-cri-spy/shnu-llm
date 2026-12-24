"""EXP-018: routing rule, routed decoding (plain for calls, penalty otherwise), runner smoke, kernel build."""
import hashlib
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from test_exp016 import _tool_conv, load, tok  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp018.json")))


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert [(s["id"], s["route_penalty"]) for s in EXP["settings"]] == [("R1", 1.2), ("R2", 1.3)]
    e17 = json.load(open(os.path.join(ROOT, "configs", "exp017.json")))
    for k in ("repetition_max", "content_word_rep_max", "valid_call_min", "false_call_max"):
        assert EXP["gates"][k] == e17["gates"][k]
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("0.10593", "0.5977", "0.0269", "0.0768", "0.66", "2283", "834,357"):
        assert x in doc


def test_is_call_start():
    assert TC.is_call_start('<tool_call>{"name"') and TC.is_call_start("  <tool_call>")
    assert TC.is_call_start("<tool_c")                    # an unfinished opening still counts
    assert not TC.is_call_start("Sure, the weather") and not TC.is_call_start("<to")


class _Scripted(torch.nn.Module):
    """Emits a fixed token sequence greedily, ignoring repetition (logit 10 on the next scripted id)."""

    def __init__(self, script, vocab, block=64):
        super().__init__()
        self.script, self.vocab = list(script), vocab
        self.cfg = ShnuConfig(vocab_size=vocab, n_layers=1, n_heads=1, d_model=8, block_size=block)
        self.start = None

    def forward(self, x, past_kv=None, use_cache=False):
        n = x.size(1) if past_kv is None else past_kv + 1
        if self.start is None:
            self.start = n
        i = n - self.start
        lg = torch.zeros(x.size(0), x.size(1), self.vocab)
        lg[:, -1, self.script[min(i, len(self.script) - 1)]] = 10.0
        lg[:, -1, 1] = 9.5                                    # runner-up, wins when the top id is penalised
        return (lg, None, n) if use_cache else (lg, None)

    def generate(self, idx, n, temperature=0, eos_id=None, use_cache=False, repetition_penalty=1.0):
        for _ in range(n):
            lg = self(idx)[0][:, -1, :]
            if repetition_penalty != 1.0:
                from shnu_llm.model import apply_repetition_controls
                lg = apply_repetition_controls(lg.clone(), idx, repetition_penalty, 0)
            idx = torch.cat([idx, lg.argmax(-1, keepdim=True)], 1)
        return idx


def test_routed_generate_plain_for_calls_penalised_otherwise(tok):
    t, _ = tok
    call = t.encode(TC.format_call("get_weather", {"city": "Mysore"})).ids
    eos = t.token_to_id("<eos>")
    prompt = torch.tensor([call[:3] + [5, 6]])            # prompt already holds the call's first tokens
    m = _Scripted(call + [eos], t.get_vocab_size())
    out = TC.routed_generate(m, prompt, len(call) + 1, t, eos, 1.3, use_cache=False)
    assert out[:len(call)] == call                        # a call is copied exactly, penalty or not
    plain = t.encode("The weather is sunny").ids
    k = TC.probe_len(t)
    script = plain * (k + 4)
    m2 = _Scripted(script, t.get_vocab_size())
    out2 = TC.routed_generate(m2, torch.tensor([plain]), k + 6, t, eos, 50.0, use_cache=False)
    assert len(out2) == k + 6 and out2[:k] == script[:k]  # probe tokens are plain
    assert 1 in out2[k:]                                  # after the probe the penalty pushes repeats down


def test_runner_smoke_keeps_weights(tmp_path, tok):
    t, tpath = tok
    R = load("run018", "scripts/run_exp018.py")
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=256)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 1}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    rows = [{"id": f"c{i}", "source": "oasst1", "messages": chat} for i in range(3)] + \
           [{"id": f"g{i}", "source": "glaive", "messages": _tool_conv()} for i in range(2)]
    (sft / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "out"
    R.EXP["frozen"].update(max_new_tokens=8, tool_max_new_tokens=8)
    R.main(["--sft-ckpt", ck, "--tokenizer", tpath, "--sft", str(sft), "--out", str(out), "--device", "cpu", "--smoke"])
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before
    r = json.load(open(out / "exp018_result.json"))
    assert list(r["settings"]) == ["R1", "R2"] and r["settings"]["R1"]["decoding"] == {"route_penalty": 1.2}
    assert r["verdict"]["G_weights"] is True and set(r["verdict"]) == {"G0", "G_weights", "selected", "PASS"}


def test_kernel_build(tmp_path):
    mkd = load("mkd18", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp018_kernel.py"), "f" * 40, "someone", "shnu-exp018",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('{REPO}/scripts/prepare_sft_exp016.py')
            < src.index('{REPO}/scripts/run_exp018.py'))
