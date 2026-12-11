"""Scripts must exit with a plain-language message (not a traceback) on tiny corpora."""
import importlib.util
import json
import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_data_tiny_corpus_message(tmp_path, monkeypatch):
    mod = _load("prepare_data")
    monkeypatch.setattr(mod, "acquire", lambda d, m: (["hello world " * 8], {"url": "x"}))
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--dataset", "shakespeare",
                                      "--out-dir", str(tmp_path), "--vocab-size", "300",
                                      "--val-ratio", "0.001", "--min-chars", "1"])
    with pytest.raises(SystemExit) as ei:
        mod.main()
    msg = str(ei.value)
    assert "corpus too small" in msg and "--val-ratio" in msg and "Fix:" in msg


def test_train_tiny_corpus_message(tmp_path, monkeypatch):
    mod = _load("train")
    cfg = json.load(open(os.path.join(_ROOT, "configs", "smoke.json")))
    cfg.update(vocab_size=300, out_dir=str(tmp_path / "run"))
    cfgp = tmp_path / "c.json"
    cfgp.write_text(json.dumps(cfg))
    monkeypatch.setattr(mod, "load_corpus", lambda n: (["hello world " * 8], {"source": "t"}))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfgp)])
    with pytest.raises(SystemExit) as ei:
        mod.main()
    msg = str(ei.value)
    assert "corpus too small" in msg and "block_size" in msg and "Fix:" in msg
