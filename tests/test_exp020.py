"""EXP-020: registration, config-driven runner (output names, UltraFeedback limit), kernel."""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_exp016 import load, tok  # noqa: E402,F401
from test_exp019 import _smoke_inputs  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp020.json")))


def test_registration():
    e19 = json.load(open(os.path.join(ROOT, "configs", "exp019.json")))
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN" and EXP["base_recipe"] == "configs/exp019.json"
    for k in ("repetition_max", "content_word_rep_max", "G2_bpb_max_increase", "G5_valid_call_min", "false_call_max",
              "G0_min_pairs"):
        assert EXP["gates"][k] == e19["gates"][k]
    assert EXP["train"]["lr"] == 1e-5 and EXP["train"]["epochs"] == 2 and EXP["data"]["uf_train_limit"] == 1000
    assert EXP["onpolicy"]["chat_prompts"] == 3500
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("0.10593", "0.5977", "0.55", "0.05", "0.9", "2283", "834,357", "3500", "1000"):
        assert x in doc


def test_runner_uses_config(tmp_path, tok):
    R = load("run020", "scripts/run_exp019.py")
    args, ck, before = _smoke_inputs(tmp_path, tok, n_uf=6)
    cfg = tmp_path / "exp020.json"
    e = dict(EXP, data=dict(EXP["data"], uf_train_limit=2))
    cfg.write_text(json.dumps(e))
    R.main(args + ["--config", str(cfg)])
    out = tmp_path / "out"
    r = json.load(open(out / "exp020_result.json"))
    assert r["experiment"] == "EXP-020" and r["pairs"]["uf_train"] == 2 and r["pairs"]["uf_test"] == 6
    saved = torch.load(out / "exp020_dpo.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["version"] == "exp020-dpo" and saved["exp020"]["sft_sha256"] == before
    assert not (out / "exp019_dpo.pt").exists()


def test_kernel_build(tmp_path):
    mkd = load("mkd20", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp020_kernel.py"), "a" * 40, "someone", "shnu-exp020",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src and '"configs/exp020.json"' in src and '"--train", "1000"' in src
    assert src.index('"-m", "pytest"') < src.index('{REPO}/scripts/run_exp019.py')
