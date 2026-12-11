import json
import os
import sys
from dataclasses import asdict

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.checkpoint_safety import build_bundle_manifest


@pytest.fixture()
def bundle(tmp_path):
    out = tmp_path / "b"
    texts = ["the quick brown fox jumps over the lazy dog " * 5] * 20
    tok = S.train_tokenizer(iter(texts), 300, str(out / "tokenizer" / "shnu_bpe.json"))
    cfg = S.ShnuConfig(vocab_size=tok.get_vocab_size(), n_layers=2, n_heads=2,
                       d_model=32, block_size=32)
    torch.manual_seed(0)
    m = S.ShnuLM(cfg)
    os.makedirs(out / "checkpoints")
    torch.save({"model": m.state_dict(), "config": asdict(cfg), "step": 7},
               out / "checkpoints" / "checkpoint_latest.pt")
    man = build_bundle_manifest(str(out), checkpoints=["checkpoint_latest.pt"])
    json.dump(man, open(out / "MANIFEST.json", "w"))
    return str(out), cfg, m
