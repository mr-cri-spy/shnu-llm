import json
import os
import shutil
import sys
from dataclasses import asdict

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.checkpoint_safety import build_bundle_manifest, sha256_file
from shnu_llm.inference import BundleError, load_bundle, verify_bundle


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


def test_clean_bundle_loads_and_matches(bundle):
    d, cfg, m = bundle
    model, tok, man = load_bundle(d, cfg)
    x = torch.randint(0, cfg.vocab_size, (1, 10))
    assert torch.equal(model(x)[0], m.eval()(x)[0])
    assert man["files"]


def test_missing_manifest_refused(bundle):
    d, cfg, _ = bundle
    os.remove(os.path.join(d, "MANIFEST.json"))
    with pytest.raises(BundleError, match="MANIFEST"):
        load_bundle(d, cfg)


def test_tampered_checkpoint_refused_before_torch_load(bundle, monkeypatch):
    d, cfg, _ = bundle
    with open(os.path.join(d, "checkpoints", "checkpoint_latest.pt"), "ab") as f:
        f.write(b"\0")
    called = []
    monkeypatch.setattr(torch, "load", lambda *a, **k: called.append(1))
    with pytest.raises(BundleError, match="size|sha256"):
        load_bundle(d, cfg)
    assert not called, "torch.load must not run on an unverified checkpoint"


def test_same_size_tamper_detected_by_hash(bundle):
    d, cfg, _ = bundle
    p = os.path.join(d, "checkpoints", "checkpoint_latest.pt")
    b = bytearray(open(p, "rb").read()); b[-5] ^= 0xFF
    open(p, "wb").write(bytes(b))
    with pytest.raises(BundleError, match="sha256 mismatch"):
        verify_bundle(d, cfg)


def test_tampered_tokenizer_refused(bundle):
    d, cfg, _ = bundle
    p = os.path.join(d, "tokenizer", "shnu_bpe.json")
    open(p, "a").write(" ")
    with pytest.raises(BundleError):
        load_bundle(d, cfg)


def test_arch_mismatch_refused(bundle):
    d, cfg, _ = bundle
    cfg2 = S.ShnuConfig(**{**asdict(cfg), "n_layers": 3})
    with pytest.raises(BundleError, match="architecture mismatch"):
        load_bundle(d, cfg2)


def test_pinned_manifest_hash(bundle):
    d, cfg, _ = bundle
    good = sha256_file(os.path.join(d, "MANIFEST.json"))
    verify_bundle(d, cfg, expected_manifest_sha256=good)
    with pytest.raises(BundleError, match="pinned"):
        verify_bundle(d, cfg, expected_manifest_sha256="0" * 64)


def test_path_traversal_in_manifest_refused(bundle):
    d, cfg, _ = bundle
    mp = os.path.join(d, "MANIFEST.json")
    man = json.load(open(mp)); man["files"][0]["arcname"] = "../evil"
    json.dump(man, open(mp, "w"))
    with pytest.raises(BundleError, match="unsafe"):
        verify_bundle(d, cfg)
