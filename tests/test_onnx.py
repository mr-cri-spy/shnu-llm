"""ONNX logits parity. Tolerance fixed before measuring: atol=1e-4 (fp32) for random-init
tiny model, at a sequence length different from the export dummy (dynamic axes)."""
import os
import sys

import pytest
import torch

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.onnx_export import export_onnx


@pytest.mark.parametrize("kv", [None, 2])
def test_onnx_logits_match_pytorch(tmp_path, kv):
    torch.manual_seed(0)
    cfg = S.ShnuConfig(vocab_size=128, n_layers=2, n_heads=4, n_kv_heads=kv, d_model=64, block_size=48)
    m = S.ShnuLM(cfg).eval()
    p = export_onnx(m, str(tmp_path / "m.onnx"), seq_len=16)
    sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    for B, T in ((1, 16), (3, 33)):
        x = torch.randint(0, 128, (B, T))
        with torch.no_grad():
            ref = m(x)[0]
        got = torch.from_numpy(sess.run(None, {"idx": x.numpy()})[0])
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-4), (got - ref).abs().max()
