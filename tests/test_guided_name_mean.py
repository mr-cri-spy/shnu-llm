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


def test_prefix_cache_gives_the_same_scores_and_calls(tok):
    """prefix_cache runs the prompt once and only the candidates' own tokens per batch: same numbers, same call."""
    from shnu_llm.model import ShnuLM
    t, _ = tok
    torch.manual_seed(0)
    m = ShnuLM(ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=2, n_heads=2, d_model=32, block_size=512)).eval()
    tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}},
        "required": ["city"]}}, {"name": "find_hotel", "parameters": {"type": "object", "properties": {}}}]
    p = _prompt(t, tools)
    texts = [GD.NAME_HEAD + "get_weather\"", GD.NAME_HEAD + "find_hotel\"", GD.NAME_HEAD + "x\"", "ab cd"]
    slow = GD.GuidedDecoder(m, t, "cpu", 40, batch=3)
    fast = GD.GuidedDecoder(m, t, "cpu", 40, batch=3, prefix_cache=True)
    with torch.no_grad():
        a, b = slow._score(p, texts), fast._score(p, texts)
        assert all(abs(x - y) < 1e-3 for x, y in zip(a, b)), (a, b)
        tail = [1, 2, 3, 1]
        a, b = slow._score(p, texts, tail=tail), fast._score(p, texts, tail=tail)
        assert all(abs(x - y) < 1e-4 for x, y in zip(a, b)), (a, b)
        u = "weather in Mysore for 3 days"
        assert slow.call(p, tools, copy_from=u) == fast.call(p, tools, copy_from=u)
        slow.copy_values = fast.copy_values = True
        assert slow.call(p, tools, copy_from=u) == fast.call(p, tools, copy_from=u)
