"""Tool-name scoring by mean log-probability (GuidedDecoder(name_mean=True)): a long name the model likes token by
token can beat a short one that summed log-probability prefers; off by default."""
import os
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


class _Flat(torch.nn.Module):
    """Every token equally likely except a mild preference for ``liked`` tokens: a short name has fewer tokens to
    pay for (summed log-probability wins), a long name made of liked tokens has the higher mean."""

    def __init__(self, t, liked):
        super().__init__()
        self.cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=16, block_size=1024)
        self.bias = torch.zeros(t.get_vocab_size())
        for i in liked:
            self.bias[i] = 3.0

    def forward(self, x):
        return (self.bias.expand(x.size(0), x.size(1), -1).clone(),)


def _prompt(t, tools):
    msgs = [{"role": "system", "content": TC.system_prompt(tools)}, {"role": "user", "content": "go"}]
    return [t.token_to_id("<bos>")] + t.encode(render_prompt(msgs)).ids


def test_name_mean_prefers_the_better_long_name(tok):
    t, _ = tok
    long_name, short_name = "get_weather_forecast_today", "zq"
    liked = set(t.encode(long_name + '"').ids) - set(t.encode(short_name + '"').ids)
    m = _Flat(t, liked)
    head = GD.NAME_HEAD
    opts = [short_name + '"', long_name + '"']
    p = _prompt(t, [{"name": short_name}, {"name": long_name}])
    d = GD.GuidedDecoder(m, t, "cpu", 60)
    s_sum = d._score(p, [head + o for o in opts])
    n_head = len(t.encode(head).ids)
    tail = [len(t.encode(head + o).ids) - n_head for o in opts]
    s_mean = d._score(p, [head + o for o in opts], tail=tail)
    assert s_mean[1] > s_mean[0]
    assert d._choose(p, head, opts, mean=True) == opts[1]
    # default (sum) is whatever the sums say; the flag is what changes the pick when they disagree
    assert d._choose(p, head, opts) == opts[max(range(2), key=lambda i: s_sum[i])]


def test_name_mean_off_by_default(tok):
    t, _ = tok
    m = _Flat(t, set())
    assert GD.GuidedDecoder(m, t, "cpu", 8).name_mean is False
    assert GD.GuidedDecoder(m, t, "cpu", 8, name_mean=True).name_mean is True
