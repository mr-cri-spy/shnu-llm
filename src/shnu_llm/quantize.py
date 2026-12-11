"""int8 dynamic quantization of the Linear layers (CPU inference only)."""
from __future__ import annotations

import copy
import io

import torch


def quantize_int8_dynamic(model: torch.nn.Module) -> torch.nn.Module:
    """Return a deep copy with every nn.Linear replaced by a dynamically-quantized
    int8 Linear (weights int8, activations quantized on the fly). The embedding
    table stays fp32. The input model is not modified."""
    from torch.ao.quantization import quantize_dynamic
    m = copy.deepcopy(model).eval().to("cpu")
    return quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)


def serialized_size_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6
