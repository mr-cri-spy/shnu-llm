"""shnu_llm.lora: starts equal to the base, trains only A and B, merges to the same function."""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm import lora as LO  # noqa: E402


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.other = nn.Linear(6, 4), nn.Linear(4, 3)

    def forward(self, x):
        return self.other(self.q_proj(x))


def test_apply_train_merge():
    torch.manual_seed(0)
    m, x = Tiny(), torch.randn(5, 6)
    ref = m(x).detach()
    names = LO.apply_lora(m, ["q_proj"], r=2, alpha=4)
    assert names == ["q_proj"] and torch.allclose(m(x), ref)               # B = 0: unchanged at start
    ps = LO.lora_parameters(m)
    assert len(ps) == 2 and all(p.requires_grad for p in ps)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "lora_" not in n)
    opt = torch.optim.SGD(ps, lr=0.5)
    for _ in range(5):
        opt.zero_grad()
        (m(x) - 1).pow(2).mean().backward()
        opt.step()
    tuned = m(x).detach()
    assert not torch.allclose(tuned, ref)
    sd = LO.lora_state_dict(m)
    assert set(sd) == {"q_proj.lora_A", "q_proj.lora_B"}
    LO.merge_lora(m)
    assert isinstance(m.q_proj, nn.Linear) and torch.allclose(m(x), tuned, atol=1e-5)


def test_no_target_raises():
    try:
        LO.apply_lora(Tiny(), ["nope"], 2, 4)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
