"""Resume RNG restore: states moved to the GPU by map_location must be copied back to CPU first."""
import numpy as np
import torch

from shnu_llm import training as T


class _OnGpu:
    """Stands in for a tensor that torch.load put on the GPU: usable only after .to('cpu')."""
    def __init__(self, t):
        self.t = t

    def to(self, dev):
        assert dev == "cpu"
        return self.t


def test_cuda_states_are_moved_to_cpu(monkeypatch):
    got = {}
    def fake_set_all(states):
        assert all(isinstance(s, torch.Tensor) and s.device.type == "cpu" and s.dtype == torch.uint8 for s in states)
        got["n"] = len(states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", fake_set_all)
    st = torch.get_rng_state()
    ckpt = {"torch_rng_state": _OnGpu(st), "numpy_rng_state": np.random.get_state(),
            "cuda_rng_state": [_OnGpu(st.clone()), _OnGpu(st.clone())]}
    assert T._restore_rng(ckpt, "cuda") is True and got["n"] == 2


def test_failure_is_reported_not_claimed(capsys):
    assert T._restore_rng({"torch_rng_state": "not a tensor"}, "cpu", verbose=True) is False
    assert "RNG restore skipped" in capsys.readouterr().out
