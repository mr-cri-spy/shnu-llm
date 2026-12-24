"""SHNU GPT packaging: export from a checkpoint's own config, --hf-repo loading, push kernel."""
import hashlib
import importlib.util
import json
import os
import sys
import types

import pytest
import torch

pytest.importorskip("safetensors")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm.cli import main  # noqa: E402
from shnu_llm.inference import load_export  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


E = _load("export_hf_pkg", "scripts/export_hf.py")


def _tokenizer(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.train_from_iterator(["hello world, how can I help you? " * 20], trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<pad>", "<bos>", "<eos>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tk.save(path)
    return tk


def test_ckpt_config_reads_own_architecture():
    cfg = E.ckpt_config({"config": {"n_layers": 3, "d_model": 48, "dropout": 0.1, "version": "exp016-sft",
                                    "not_a_field": 1}})
    assert cfg.n_layers == 3 and cfg.d_model == 48 and cfg.dropout == 0.0 and cfg.version == "exp016-sft"
    with pytest.raises(ValueError):
        E.ckpt_config({"model": {}})


@pytest.fixture()
def exported(tmp_path):
    tk = _tokenizer(str(tmp_path / "tok.json"))
    cfg = S.ShnuConfig(vocab_size=tk.get_vocab_size(), n_layers=2, n_heads=2, d_model=32, block_size=64)
    torch.manual_seed(0)
    ref = S.ShnuLM(cfg).eval()
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ref.state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 3}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    out = str(tmp_path / "export")
    assert E.main(["--ckpt", ck, "--tokenizer", str(tmp_path / "tok.json"), "--out", out,
                   "--config-from-ckpt", "--version", "shnu-gpt-exp016"]) == 0
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before
    return out, ref, cfg, before


def test_export_from_ckpt_config_roundtrips(exported):
    out, ref, cfg, ck_sha = exported
    man = json.load(open(os.path.join(out, "export_manifest.json")))
    assert man["roundtrip_logits_equal"] and man["inputs"]["checkpoint_sha256"] == ck_sha
    assert json.load(open(os.path.join(out, "config.json")))["version"] == "shnu-gpt-exp016"
    m, tok, cfg2, _ = load_export(out)
    assert (cfg2.n_layers, cfg2.d_model, cfg2.block_size) == (2, 32, 64)
    x = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        assert torch.equal(ref(x)[0], m(x)[0])


def test_wrong_architecture_without_flag_fails(exported, tmp_path):
    out, _, _, _ = exported
    ck = os.path.join(os.path.dirname(out), "exp016_sft.pt")
    with pytest.raises(Exception):
        E.main(["--ckpt", ck, "--tokenizer", str(tmp_path / "tok.json"), "--out", str(tmp_path / "x")])


def test_cli_hf_repo_fetches_and_verifies(exported, monkeypatch, capsys):
    out, _, _, _ = exported
    calls = []

    def fake_snapshot_download(repo_id, revision=None, repo_type=None, allow_patterns=None):
        calls.append((repo_id, revision, repo_type, tuple(allow_patterns)))
        return out
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot_download))
    assert main(["info", "--hf-repo", "Kirancrispy/shnu-gpt", "--hf-revision", "abc123"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["export"]["verified"] is True
    assert calls[0][:3] == ("Kirancrispy/shnu-gpt", "abc123", "model")
    assert "export_manifest.json" in calls[0][3] and "model.safetensors" in calls[0][3]
    assert main(["generate", "--hf-repo", "Kirancrispy/shnu-gpt", "--prompt", "hello", "--max-new-tokens", "3"]) == 0
    with pytest.raises(SystemExit):
        main(["generate", "--hf-repo", "Kirancrispy/shnu-gpt", "--export", out, "--prompt", "hi"])


def test_cli_hf_repo_refuses_tampered_download(exported, monkeypatch):
    out, _, _, _ = exported
    with open(os.path.join(out, "model.safetensors"), "ab") as f:
        f.write(b"x")
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(snapshot_download=lambda *a, **k: out))
    with pytest.raises(SystemExit, match="refusing to load export"):
        main(["generate", "--hf-repo", "Kirancrispy/shnu-gpt", "--prompt", "hi"])


def test_push_kernel_build(tmp_path):
    mkd = _load("mkd_pkg", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/push_shnu_gpt_hf.py"), "b" * 40, "someone", "shnu-gpt-push",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src and 'REPO_ID = "Kirancrispy/shnu-gpt"' in src
    i_test, i_export = src.index('"-m", "pytest"'), src.index('scripts/export_hf.py"')
    i_private, i_upload = src.index("private=True"), src.index("upload_folder(")
    assert i_test < i_export < i_private < i_upload
    assert src.index("repo_info(REPO_ID).private") < i_upload
    assert i_upload < src.index('"PUSH DONE"') < src.index('"serve", "--hf-repo", REPO_ID') < src.index('"SERVE OK"')
    assert '"tools": tools' in src and 'chat_r.get("tool_call") is None' in src     # one call, one plain reply
    assert os.path.exists(os.path.join(ROOT, "docs/MODEL_CARD_SHNU_GPT.md"))
