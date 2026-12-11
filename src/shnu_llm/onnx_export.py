"""ONNX export of the full-sequence forward pass (logits only, no KV-cache)."""
from __future__ import annotations

import torch


class _LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, idx):
        return self.m(idx)[0]


def export_onnx(model, path: str, seq_len: int = 16, opset: int = 17) -> str:
    """Export with dynamic batch and sequence axes. Uses the legacy TorchScript
    exporter (dynamo=False) for stability across torch versions."""
    m = _LogitsOnly(model.eval().to("cpu")).eval()
    dummy = torch.randint(0, model.cfg.vocab_size, (1, seq_len))
    torch.onnx.export(m, (dummy,), path, input_names=["idx"], output_names=["logits"],
                      dynamic_axes={"idx": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}},
                      opset_version=opset, dynamo=False)
    return path
