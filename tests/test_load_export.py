"""Verified, pickle-free loading of scripts/export_hf.py folders (safetensors)."""
import hashlib
import importlib.util
import json
import os
import sys

import pytest
import torch

pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm.cli import main  # noqa: E402
from shnu_llm.inference import BundleError, load_export, verify_export  # noqa: E402

spec = importlib.util.spec_from_file_location("export_hf", os.path.join(ROOT, "scripts", "export_hf.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture()
def export(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(["hello world " * 20], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    cfg = S.ShnuConfig(vocab_size=tk.get_vocab_size(), n_layers=2, n_heads=2, d_model=32, block_size=16)
    torch.manual_seed(0)
    ref = S.ShnuLM(cfg).eval()
    save_file(E.export_state_dict(ref.state_dict()), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg.__dict__))
    tk.save(str(tmp_path / "tokenizer.json"))
    names = ("model.safetensors", "config.json", "tokenizer.json")
    (tmp_path / "export_manifest.json").write_text(json.dumps(
        {"outputs": {n: _sha(str(tmp_path / n)) for n in names}}))
    return str(tmp_path), ref, cfg


def test_clean_export_loads_exactly(export):
    d, ref, cfg = export
    m, tok, cfg2, _ = load_export(d)
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        assert torch.equal(ref(x)[0], m(x)[0])


def test_tampered_weights_refused(export):
    d, _, _ = export
    with open(os.path.join(d, "model.safetensors"), "ab") as f:
        f.write(b"x")
    with pytest.raises(BundleError, match="sha256 mismatch"):
        load_export(d)


def test_tampered_config_refused(export):
    d, _, _ = export
    p = os.path.join(d, "config.json")
    cfg = json.load(open(p)); cfg["n_layers"] = 3
    json.dump(cfg, open(p, "w"))
    with pytest.raises(BundleError, match="sha256 mismatch"):
        verify_export(d)


def test_missing_manifest_refused(export):
    d, _, _ = export
    os.remove(os.path.join(d, "export_manifest.json"))
    with pytest.raises(BundleError, match="unverifiable"):
        load_export(d)


def test_manifest_missing_entry_refused(export):
    d, _, _ = export
    p = os.path.join(d, "export_manifest.json")
    m = json.load(open(p)); del m["outputs"]["tokenizer.json"]
    json.dump(m, open(p, "w"))
    with pytest.raises(BundleError, match="does not list"):
        verify_export(d)


def test_pinned_manifest_hash(export):
    d, _, _ = export
    with pytest.raises(BundleError, match="pinned"):
        verify_export(d, "0" * 64)
    verify_export(d, _sha(os.path.join(d, "export_manifest.json")))


def test_cli_info_and_refusal(export, capsys):
    d, _, _ = export
    assert main(["info", "--export", d]) == 0
    assert '"verified": true' in capsys.readouterr().out
    with open(os.path.join(d, "model.safetensors"), "ab") as f:
        f.write(b"x")
    with pytest.raises(SystemExit, match="refusing to load export"):
        main(["generate", "--export", d, "--prompt", "hi"])


def test_cli_requires_source(capsys):
    with pytest.raises(SystemExit, match="--bundle or --export"):
        main(["generate", "--prompt", "hi"])


def test_cli_generate_from_export(export, capsys):
    d, _, _ = export
    assert main(["generate", "--export", d, "--prompt", "hello", "--max-new-tokens", "4"]) == 0
    assert capsys.readouterr().out.strip()
