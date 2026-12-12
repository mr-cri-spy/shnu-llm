"""scripts/export_hf.py: tied-weight handling and exact round-trip."""
import importlib.util
import json
import os
import sys

import pytest
import torch

pytest.importorskip("safetensors")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402

spec = importlib.util.spec_from_file_location("export_hf", os.path.join(ROOT, "scripts", "export_hf.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def tiny():
    return S.ShnuConfig(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=16)


def test_drops_tied_head_only():
    sd = S.ShnuLM(tiny()).state_dict()
    out = E.export_state_dict(sd)
    assert "lm_head.weight" not in out
    assert set(out) == set(sd) - {"lm_head.weight"}


def test_rejects_untied_head():
    sd = dict(S.ShnuLM(tiny()).state_dict())
    sd["lm_head.weight"] = sd["lm_head.weight"].clone() + 1
    with pytest.raises(ValueError):
        E.export_state_dict(sd)


def test_roundtrip_exact(tmp_path):
    from safetensors.torch import save_file
    cfg = tiny()
    torch.manual_seed(0)
    ref = S.ShnuLM(cfg).eval()
    save_file(E.export_state_dict(ref.state_dict()), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg.__dict__))
    _, m = E.load_export(str(tmp_path))
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        assert torch.equal(ref(x)[0], m(x)[0])
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()
