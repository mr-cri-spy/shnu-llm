"""resolve_dtype('auto') must pick fp16, not emulated bf16, on pre-Ampere GPUs (PILOT-3.2 finding)."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm import utils  # noqa: E402


def _fake_gpu(monkeypatch, capability, bf16_reported=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16_reported)


def test_auto_on_t4_is_fp16_even_if_torch_reports_bf16(monkeypatch):
    _fake_gpu(monkeypatch, (7, 5), bf16_reported=True)          # Tesla T4, emulated bf16
    assert utils.resolve_dtype(ShnuConfig(dtype="auto"), "cuda") == torch.float16


def test_auto_on_ampere_is_bf16(monkeypatch):
    _fake_gpu(monkeypatch, (8, 0))                               # A100
    assert utils.resolve_dtype(ShnuConfig(dtype="auto"), "cuda") == torch.bfloat16


def test_explicit_dtypes_and_cpu_unchanged(monkeypatch):
    _fake_gpu(monkeypatch, (7, 5))
    assert utils.resolve_dtype(ShnuConfig(dtype="bfloat16"), "cuda") == torch.bfloat16
    assert utils.resolve_dtype(ShnuConfig(dtype="float32"), "cuda") == torch.float32
    assert utils.resolve_dtype(ShnuConfig(dtype="auto"), "cpu") == torch.float32
