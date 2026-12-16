"""Proof that a training run started from SHNU's own random initialization.

At the first step of a run (not on resume), :func:`shnu_llm.training.train` hashes the model's
starting weights with :func:`state_dict_sha256` and stores the result in every checkpoint under
``provenance["start_state_sha256"]``. A resumed run carries the original value forward.

:func:`verify_random_init` rebuilds the model exactly as a from-scratch run does
(``set_seed(cfg.seed)`` then ``ShnuLM(cfg)``) and compares the hash. A match shows the run began
from the project's own random weights; a fine-tune that starts from an earlier checkpoint will
(correctly) not match. The hash depends on the PyTorch version, so record it with the run
(``provenance["torch"]``) and verify with the same version.
"""
from __future__ import annotations

import hashlib
from typing import Mapping, Optional

import torch


def state_dict_sha256(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Content hash of model weights: key names, shapes, dtypes and raw values."""
    digest = hashlib.sha256()
    # torch.compile wraps the module and prefixes keys with "_orig_mod."; the weights are the same
    items = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    for key in sorted(items):
        tensor = items[key].detach().to("cpu").contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        if tensor.numel():
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())  # reshape: 0-d tensors
    return digest.hexdigest()


def start_provenance(model: torch.nn.Module) -> dict:
    """Provenance recorded at step 0 of a run."""
    return {
        "start_state_sha256": state_dict_sha256(model.state_dict()),
        "torch": str(torch.__version__),
        "pretrained_llm_weights": None,
    }


def checkpoint_provenance(ckpt: dict) -> Optional[dict]:
    """The provenance block of a loaded checkpoint, or None for older checkpoints."""
    prov = ckpt.get("provenance")
    return prov if isinstance(prov, dict) else None


def verify_random_init(cfg, fingerprint: str) -> dict:
    """Rebuild the from-scratch initialization for ``cfg`` and compare its hash with ``fingerprint``."""
    from .model import ShnuLM
    from .utils import set_seed

    set_seed(cfg.seed)
    model = ShnuLM(cfg)
    rebuilt = state_dict_sha256(model.state_dict())
    return {"match": rebuilt == fingerprint, "rebuilt": rebuilt, "expected": fingerprint,
            "seed": cfg.seed, "torch": str(torch.__version__)}
