"""EXP-010: registration consistency, runner smoke (stop + resume) on tiny shards, kernel build."""
import importlib.util
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EXP = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))


def test_registration_consistent():
    t, m = EXP["train"], EXP["model"]
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert t["tokens_per_step"] == t["batch_size"] * t["grad_accum_steps"] * m["block_size"]
    assert t["tokens_total"] == t["max_steps"] * t["tokens_per_step"]
    assert t["tokens_total"] >= 20 * m["params_expected"]
    arch = json.load(open(os.path.join(ROOT, m["arch_config"])))
    assert all(arch[k] == m[k] for k in ("vocab_size", "n_layers", "n_heads", "d_model", "block_size"))
    prep = json.load(open(os.path.join(ROOT, EXP["data"]["prep_config"])))
    assert prep["revision"] == EXP["data"]["dataset_revision"] and prep["tokenizer_sha256"] == m["tokenizer_sha256"]
    assert prep["target_train_tokens"] >= t["tokens_total"]


def test_param_count_matches_registration():
    R = load("run_exp010", "scripts/run_exp010.py")
    cfg = R.build_cfg("/tmp/unused")
    with torch.device("meta"):
        n = sum(p.numel() for p in ShnuLM(cfg).parameters())
    assert n == EXP["model"]["params_expected"]


def test_runner_smoke_stop_and_resume(tmp_path):
    R = load("run_exp010", "scripts/run_exp010.py")
    data = tmp_path / "data"
    w = {s: SH.ShardWriter(str(data), s, 400) for s in ("train", "val")}
    docs = [{"id": f"d{i}", "text": "x" * (20 + i % 30)} for i in range(400)]
    SH.tokenize_documents(docs, lambda ts: [[(len(t) + j) % 30 + 4 for j in range(len(t))] for t in ts], 3, w, 200)
    SH.write_manifest(str(data), {s: w[s].close() for s in w}, 3, {})
    out = tmp_path / "out"
    assert R.main(["--data", str(data), "--out", str(out), "--wall-hours", "0", "--device", "cpu", "--smoke"]) == 0
    s1 = json.load(open(next(out.glob("session_000000-*.json"))))
    assert not s1["finished"] and s1["end_step"] == 1
    latest = str(out / "checkpoints" / "checkpoint_latest.pt")
    assert R.main(["--data", str(data), "--out", str(out), "--wall-hours", "5", "--device", "cpu", "--smoke",
                   "--resume", latest]) == 0
    s2 = json.load(open(next(out.glob("session_000001-*.json"))))
    assert s2["finished"] and s2["end_step"] == 6 and s2["all_logged_losses_finite"]
    # the run must provably start from SHNU's own seeded random init, also after the resume
    from shnu_llm.provenance import verify_random_init
    final = torch.load(latest, map_location="cpu", weights_only=False)
    fp = final["provenance"]["start_state_sha256"]
    assert verify_random_init(R.build_cfg(str(out), smoke=True), fp)["match"]


def test_kernel_build_sets_wall_hours(tmp_path):
    mkd = load("mkd", "scripts/kaggle/make_kernel_dir.py")
    meta = mkd.build(os.path.join(ROOT, "scripts/kaggle/exp010_kernel.py"), "b" * 40, "someone", "shnu-exp010-s1",
                     str(tmp_path / "k"), kernel_sources=["someone/shnu-fineweb-prep"], values={"WALL_HOURS": "1.0"})
    src = open(tmp_path / "k" / "kernel.py").read()
    assert 'WALL_HOURS = "1.0"' in src and "@@" not in src
    assert meta["enable_gpu"] == "true" and meta["machine_shape"] == "NvidiaTeslaT4"
    with pytest.raises(ValueError, match="unset placeholders"):
        mkd.build(os.path.join(ROOT, "scripts/kaggle/exp010_kernel.py"), "b" * 40, "someone", "shnu-exp010-s1",
                  str(tmp_path / "k2"))


def test_kernel_copies_shards_to_local_disk():
    src = open(os.path.join(ROOT, "scripts", "kaggle", "exp010_kernel.py")).read()
    assert "shutil.copytree(data, local)" in src
    assert src.index("copytree") < src.index("cmd = [")   # training reads the local copy
