"""EXP-026 Copied values: registration (only the call decoding changes vs EXP-025), copy spans, the decoder picking
a copied span over a worse free value, and the kernel."""
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import guided as GD  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.sft import render_prompt  # noqa: E402
from test_exp016 import tok  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp026.json")))
E25 = json.load(open(os.path.join(ROOT, "configs", "exp025.json")))


def test_registration_changes_only_value_copying():
    assert EXP["experiment"]["id"] == "EXP-026" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp025.json"
    for k in ("model", "data", "train", "gates", "trained"):
        assert EXP[k] == E25[k], k
    assert EXP["eval"]["call_decoding"] == "guided_copy" and E25["eval"]["call_decoding"] == "guided"
    assert {k: v for k, v in EXP["eval"].items() if not k.startswith("call_decoding")} == \
        {k: v for k, v in E25["eval"].items() if not k.startswith("call_decoding")}
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_copy_spans():
    sp = GD.copy_spans("What's the weather in New York, today?")
    assert "New York" in sp and "today" in sp and "New York, today" in sp and "York" in sp
    assert all(s == s.strip(" ,?") for s in sp) and len(sp) == len(set(sp))
    assert len(GD.copy_spans("a b c d e f g h i j", max_words=2)) == 19
    assert len(GD.copy_spans(" ".join(str(i) for i in range(100)), limit=50)) == 50
    assert GD.copy_spans("") == []


class _PreferSpan(torch.nn.Module):
    """The model prefers the tokens of ``word`` over everything, so free decoding never closes the string and runs
    out of budget (unclosed, as in EXP-025); with copying, a span from the request still closes the call."""

    def __init__(self, t, word):
        super().__init__()
        self.cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=16, block_size=1024)
        self.bias = torch.zeros(t.get_vocab_size())
        self.bias[t.encode('"').ids[0]] = 4.0
        for i in t.encode(word).ids:
            self.bias[i] = 5.0

    def forward(self, x):
        return (self.bias.expand(x.size(0), x.size(1), -1).clone(),)


def test_copy_value_can_win(tok):
    t, _ = tok
    word = "fox"
    tools = [{"name": "find", "parameters": {"type": "object", "properties": {"animal": {"type": "string"}},
                                             "required": ["animal"]}}]
    msgs = [{"role": "system", "content": TC.system_prompt(tools)}, {"role": "user", "content": f"find the {word}"}]
    prompt = [t.token_to_id("<bos>")] + t.encode(render_prompt(msgs)).ids
    m = _PreferSpan(t, word)
    free = GD.GuidedDecoder(m, t, "cpu", 60).call(prompt, tools, copy_from=f"find the {word}")
    assert TC.is_call(free) and TC.parse_call(free) is None                     # copy off: unclosed, as EXP-025
    got = TC.parse_call(GD.GuidedDecoder(m, t, "cpu", 60, copy_values=True).call(prompt, tools,
                                                                                    copy_from=f"find the {word}"))
    assert got is not None and got["name"] == "find" and got["arguments"]["animal"] in GD.copy_spans(f"find the {word}")


def test_runner_reads_exp026_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp026.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.guided_on(), R.last_user([{'role': 'user', 'content': 'a'}, {'role': 'assistant', 'content': 'b'}]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp026", "True", "a"]


def test_kernel_points_at_exp026():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp026_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp026.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp026"' in src and "tests/test_exp026.py" in src and "tests/test_exp025.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and '"--trained-ckpt"' in src
