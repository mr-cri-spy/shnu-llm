"""EXP-010 Kaggle kernels: input discovery guards (training session, gate eval) and builds."""
import hashlib
import importlib.util
import json
import os

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_K = "scripts/kaggle/exp010_kernel.py"
EVAL_K = "scripts/kaggle/eval_exp010_kernel.py"
EXP = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))
BASE, TOK = b"v0.2.1 candidate weights", b'{"model": {"type": "BPE"}}'


def load(rel, monkeypatch=None):
    if monkeypatch is not None:          # kernels run main() on import unless told not to
        monkeypatch.setenv("SHNU_KERNEL_IMPORT_ONLY", "1")
    spec = importlib.util.spec_from_file_location(os.path.basename(rel)[:-3], os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(b):
    return hashlib.sha256(b).hexdigest()


def put(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


def shards(root):
    d = root / "shnu-fineweb-prep" / "fineweb_shards"
    for f in ("manifest.json", "train_000.bin", "val_000.bin"):
        put(d / f)
    return str(d)


def ckpt(root, session, data):
    return put(root / f"shnu-exp010-{session}" / "exp010" / "checkpoints" / "checkpoint_latest.pt", data)


# --- training-session kernel ---------------------------------------------------------------------

def test_train_kernel_first_session_has_no_resume(tmp_path, monkeypatch):
    k = load(TRAIN_K, monkeypatch)       # importing ran no git clone / training: main() was skipped
    data = shards(tmp_path)
    assert k.find_inputs(str(tmp_path)) == (data, None)


def test_train_kernel_resumes_from_the_one_mounted_checkpoint(tmp_path, monkeypatch):
    k = load(TRAIN_K, monkeypatch)
    data = shards(tmp_path)
    r4 = ckpt(tmp_path, "r4", b"step 47371")
    assert k.find_inputs(str(tmp_path)) == (data, r4)


def test_train_kernel_refuses_two_different_checkpoints(tmp_path, monkeypatch):
    # "Copy & Edit" of r4 keeps r3 attached; adding r4 without removing r3 must not train from either.
    k = load(TRAIN_K, monkeypatch)
    shards(tmp_path)
    ckpt(tmp_path, "r3", b"step 40352")
    ckpt(tmp_path, "r4", b"step 47371")
    with pytest.raises(SystemExit, match="more than one EXP-010 checkpoint") as e:
        k.find_inputs(str(tmp_path))
    assert "shnu-exp010-r3" in str(e.value) and "shnu-exp010-r4" in str(e.value)


def test_train_kernel_accepts_one_output_mounted_twice(tmp_path, monkeypatch):
    k = load(TRAIN_K, monkeypatch)
    data = shards(tmp_path)
    a = ckpt(tmp_path, "r4", b"step 47371")
    b = put(tmp_path / "notebooks" / "shnu-exp010-r4" / "exp010" / "checkpoints" / "checkpoint_latest.pt",
            b"step 47371")
    assert k.find_inputs(str(tmp_path)) == (data, min(a, b))


def test_train_kernel_needs_the_shards(tmp_path, monkeypatch):
    k = load(TRAIN_K, monkeypatch)
    ckpt(tmp_path, "r4", b"step 47371")
    with pytest.raises(SystemExit, match="fineweb_shards"):
        k.find_inputs(str(tmp_path))


# --- gate-eval kernel ----------------------------------------------------------------------------

def eval_tree(root, sessions=(("r6", b"final"),)):
    data = shards(root)
    cks = [ckpt(root, s, b) for s, b in sessions]
    exp006 = root / "shnu-exp006-ul-finetune" / "exp006"
    put(exp006 / "other.pt", b"not the candidate")
    base = put(exp006 / "exp006_candidate.pt", BASE)
    tok = put(root / "shnu-llm-v02" / "run (1)" / "tokenizer" / "shnu_bpe.json", TOK)
    put(root / "shnu-llm-v02" / "run (1)" / "tokenizer" / "other.json", b"{}")
    return data, cks, base, tok


def test_eval_kernel_finds_every_input_by_sha(tmp_path, monkeypatch):
    k = load(EVAL_K, monkeypatch)
    data, (final,), base, tok = eval_tree(tmp_path)
    assert k.find_inputs(str(tmp_path), sha(BASE), sha(TOK)) == {
        "ckpt": final, "data": data, "baseline": base, "tokenizer": tok}


def test_eval_kernel_names_every_missing_input(tmp_path, monkeypatch):
    k = load(EVAL_K, monkeypatch)
    with pytest.raises(SystemExit) as e:
        k.find_inputs(str(tmp_path), sha(BASE), sha(TOK))
    msg = str(e.value)
    assert "fineweb_shards" in msg and "EXP-010 checkpoint" in msg and sha(BASE) in msg and sha(TOK) in msg


def test_eval_kernel_refuses_two_different_checkpoints(tmp_path, monkeypatch):
    k = load(EVAL_K, monkeypatch)
    eval_tree(tmp_path, sessions=(("r5", b"step 72000"), ("r6", b"step 76900")))
    with pytest.raises(SystemExit, match="more than one EXP-010 checkpoint"):
        k.find_inputs(str(tmp_path), sha(BASE), sha(TOK))


def test_eval_kernel_evaluates_only_the_final_step(tmp_path, monkeypatch):
    k = load(EVAL_K, monkeypatch)
    p = tmp_path / "c.pt"
    torch.save({"step": 47371}, p)
    with pytest.raises(SystemExit, match="not the final 76900"):
        k.check_final(str(p), EXP["train"]["max_steps"])
    torch.save({"step": 76900}, p)
    assert k.check_final(str(p), EXP["train"]["max_steps"]) == 76900


def test_eval_kernel_takes_its_shas_from_the_registration():
    src = open(os.path.join(ROOT, EVAL_K)).read()
    assert 'exp["baseline"]["sha256"]' in src and 'exp["model"]["tokenizer_sha256"]' in src
    assert 'exp["train"]["max_steps"]' in src
    assert all(len(h) == 64 for h in (EXP["baseline"]["sha256"], EXP["model"]["tokenizer_sha256"]))


def test_eval_kernel_builds_cpu_only(tmp_path):
    mkd = load("scripts/kaggle/make_kernel_dir.py")
    meta = mkd.build(os.path.join(ROOT, EVAL_K), "c" * 40, "someone", "shnu-exp010-eval", str(tmp_path / "k"),
                     datasets=["someone/shnu-llm-v02"], cpu_only=True,
                     kernel_sources=["someone/shnu-exp010-r6", "someone/shnu-fineweb-prep",
                                     "someone/shnu-exp006-ul-finetune"])
    src = open(tmp_path / "k" / "kernel.py").read()
    assert f'COMMIT = "{"c" * 40}"' in src and "@@" not in src
    assert meta["enable_gpu"] == "false" and "machine_shape" not in meta and meta["is_private"] == "true"
