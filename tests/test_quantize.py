"""int8 logit parity. Thresholds were fixed BEFORE measuring (see docs/ROADMAP.md 1.5):
  relative max-abs logit error <= 0.10 of fp32 max |logit|, top-1 agreement >= 0.80,
  quantized weights strictly smaller than fp32 Linear weights.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.quantize import quantize_int8_dynamic, serialized_size_mb

REL_ERR_MAX = 0.10
TOP1_MIN = 0.80


def tiny():
    torch.manual_seed(0)
    cfg = S.ShnuConfig(vocab_size=512, n_layers=3, n_heads=4, d_model=128, block_size=64)
    return S.ShnuLM(cfg).eval(), cfg


def test_int8_logit_parity_and_size():
    m, cfg = tiny()
    q = quantize_int8_dynamic(m)
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, cfg.vocab_size, (4, 48), generator=g)
    with torch.no_grad():
        a, _ = m(x)
        b, _ = q(x)
    rel = (a - b).abs().max().item() / a.abs().max().item()
    top1 = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    print(f"rel_err={rel:.4f} top1={top1:.4f}")
    assert rel <= REL_ERR_MAX
    assert top1 >= TOP1_MIN
    assert serialized_size_mb(q) < serialized_size_mb(m)


def test_input_model_not_modified_and_cache_generate_works():
    m, cfg = tiny()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    q = quantize_int8_dynamic(m)
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    p = torch.tensor([[1, 2, 3]])
    a = q.generate(p.clone(), 10, temperature=0.0)
    b = q.generate(p.clone(), 10, temperature=0.0, use_cache=True)
    assert torch.equal(a, b)
