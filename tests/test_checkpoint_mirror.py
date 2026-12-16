"""Checkpoint mirror: copies during training, never overwrites step checkpoints, private uploads."""
import hashlib
import json
import os
import stat
import sys

import pytest
import torch

import shnu_llm as S
from shnu_llm.checkpoint_mirror import CheckpointMirror, KaggleDatasetUploader, PersistError
from shnu_llm.training import train


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _write(path, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def _fake_kaggle(tmp_path, existing=False):
    """A stand-in `kaggle` CLI that records its arguments and copies the folder it is given."""
    store = tmp_path / "fake_kaggle_store"
    store.mkdir()
    script = tmp_path / "kaggle"
    script.write_text(f"""#!{sys.executable}
import json, os, shutil, sys
store = {str(store)!r}
args = sys.argv[1:]
with open(os.path.join(store, "calls.jsonl"), "a") as fh:
    fh.write(json.dumps(args) + "\\n")
exists = os.path.exists(os.path.join(store, "created")) or {existing!r}
if args[:2] == ["datasets", "create"]:
    if exists:
        print("409 - Conflict: dataset already exists"); sys.exit(1)
    open(os.path.join(store, "created"), "w").close()
if args[:2] in (["datasets", "create"], ["datasets", "version"]):
    src = args[args.index("-p") + 1]
    n = len([d for d in os.listdir(store) if d.startswith("v")])
    shutil.copytree(src, os.path.join(store, f"v{{n}}"))
print("ok")
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script), store


def test_refuses_non_empty_persist_dir(tmp_path):
    (tmp_path / "persist").mkdir()
    (tmp_path / "persist" / "old.pt").write_bytes(b"x")
    with pytest.raises(PersistError):
        CheckpointMirror(tmp_path / "ck", tmp_path / "persist").open()


def test_copies_verified_and_never_overwrites_step_files(tmp_path):
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist).open()
    _write(ck / "checkpoint_step_000100.pt", b"step100-v1")
    _write(ck / "checkpoint_latest.pt", b"latest-v1")
    _write(ck / "checkpoint_best.pt.tmp", b"half-written")          # in-progress save: ignored
    r = m.sync_once()
    assert sorted(r["copied"]) == ["checkpoint_latest.pt", "checkpoint_step_000100.pt"]
    assert not (persist / "checkpoint_best.pt.tmp").exists()
    # the run rewrites latest (allowed to replace) and, abnormally, the step file (must be kept)
    _write(ck / "checkpoint_latest.pt", b"latest-v2")
    _write(ck / "checkpoint_step_000100.pt", b"step100-OTHER")
    m.sync_once()
    assert (persist / "checkpoint_latest.pt").read_bytes() == b"latest-v2"
    assert (persist / "checkpoint_step_000100.pt").read_bytes() == b"step100-v1"
    # the run prunes the step file; the persisted copy stays
    os.remove(ck / "checkpoint_step_000100.pt")
    m.sync_once()
    assert (persist / "checkpoint_step_000100.pt").exists()
    manifest = json.loads((persist / "MANIFEST.json").read_text())["files"]
    assert manifest["checkpoint_step_000100.pt"]["step"] == 100
    sums = (persist / "SHA256SUMS").read_text()
    assert f"{_sha(persist / 'checkpoint_latest.pt')}  checkpoint_latest.pt" in sums
    assert m.verify()["ok"]
    assert set(os.listdir(ck)) == {"checkpoint_latest.pt", "checkpoint_best.pt.tmp"}  # run dir untouched


def test_validator_rejects_bad_copy(tmp_path):
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist, validator=lambda p: False).open()
    _write(ck / "checkpoint_step_000001.pt", b"x")
    assert m.sync_once()["copied"] == []
    assert not (persist / "checkpoint_step_000001.pt").exists()
    m.sync_once()
    log = (persist / "PERSIST_LOG.jsonl").read_text()
    assert log.count('"rejected"') == 1                         # same bad file not retried every poll
    _write(ck / "checkpoint_step_000001.pt", b"xy")              # a changed file is checked again
    m.sync_once()
    assert (persist / "PERSIST_LOG.jsonl").read_text().count('"rejected"') == 2


def test_mirror_during_real_training_run(tmp_path):
    cfg = S.ShnuConfig(vocab_size=64, block_size=16, n_layers=1, n_heads=2, d_model=32, d_ff=64,
                       batch_size=2, max_steps=6, warmup_steps=1, eval_interval=2, eval_iters=1,
                       checkpoint_interval=2, sample_interval=10_000, log_interval=10_000,
                       dtype="float32", out_dir=str(tmp_path / "run"), seed=3)

    class DS:
        data = torch.randint(0, 64, (400,), generator=torch.Generator().manual_seed(0))

        def get_batch(self, b, gen):
            ix = torch.randint(0, 380, (b,), generator=gen)
            return (torch.stack([self.data[i:i + 16] for i in ix]),
                    torch.stack([self.data[i + 1:i + 17] for i in ix]))

    S.set_seed(cfg.seed)
    m = CheckpointMirror(os.path.join(cfg.out_dir, "checkpoints"), tmp_path / "persist", poll_seconds=0.05).open()
    m.start()
    try:
        train(S.ShnuLM(cfg), {"train": DS(), "val": DS()}, cfg, "cpu", verbose=False, keep_last_checkpoints=1)
    finally:
        status = m.stop()
    persisted = set(status["persisted"])
    # the run kept only the newest step file; the mirror kept every one it saw, plus latest and best
    assert {"checkpoint_latest.pt", "checkpoint_best.pt", "checkpoint_step_000004.pt"} <= persisted
    assert _sha(tmp_path / "persist" / "checkpoint_latest.pt") == \
        _sha(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"))
    ck = torch.load(tmp_path / "persist" / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 6 and "start_state_sha256" in ck["provenance"]
    assert status["errors"] == []


def test_uploader_creates_private_dataset_then_versions(tmp_path, monkeypatch):
    cli, store = _fake_kaggle(tmp_path)
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("KAGGLE_KEY", "not-a-real-key")
    up = KaggleDatasetUploader("someone/shnu-ckpt-test", cli=cli)
    assert up.preflight() is None
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist, uploader=up).open()
    meta = json.loads((persist / "dataset-metadata.json").read_text())
    assert meta["id"] == "someone/shnu-ckpt-test"
    _write(ck / "checkpoint_step_000002.pt", b"a")
    assert m.sync_once()["upload"]["ok"]
    _write(ck / "checkpoint_step_000004.pt", b"b")
    assert m.sync_once()["upload"]["ok"]
    assert m.sync_once()["upload"] is None                     # nothing new: no extra version
    calls = [json.loads(l) for l in (store / "calls.jsonl").read_text().splitlines()]
    assert [c[:2] for c in calls] == [["datasets", "create"], ["datasets", "version"]]
    assert not any("--public" in c or "-u" in c for c in calls)
    assert {"checkpoint_step_000002.pt", "checkpoint_step_000004.pt", "SHA256SUMS"} <= set(os.listdir(store / "v1"))
    log = (persist / "PERSIST_LOG.jsonl").read_text()
    assert "not-a-real-key" not in log


def test_uploader_refuses_existing_dataset_unless_allowed(tmp_path, monkeypatch):
    cli, store = _fake_kaggle(tmp_path, existing=True)
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    ck = tmp_path / "ck"
    _write(ck / "checkpoint_step_000002.pt", b"a")

    m = CheckpointMirror(ck, tmp_path / "p1", uploader=KaggleDatasetUploader("someone/shnu-x-test", cli=cli)).open()
    r = m.sync_once()["upload"]
    assert not r["ok"] and "refused" in r
    calls = [json.loads(l) for l in (store / "calls.jsonl").read_text().splitlines()]
    assert [c[:2] for c in calls] == [["datasets", "create"]]   # never versioned the existing dataset

    m2 = CheckpointMirror(ck, tmp_path / "p2", uploader=KaggleDatasetUploader(
        "someone/shnu-x-test", cli=cli, allow_existing=True)).open()
    assert m2.sync_once()["upload"]["ok"]


def test_failed_upload_does_not_break_or_lose_copies(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    up = KaggleDatasetUploader("someone/shnu-y-test", cli=str(tmp_path / "missing-cli"))
    assert up.preflight() is not None
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist, uploader=up, retry_after_seconds=3600).open()
    _write(ck / "checkpoint_step_000002.pt", b"a")
    r = m.sync_once()
    assert r["copied"] == ["checkpoint_step_000002.pt"] and not r["upload"]["ok"]
    assert m.sync_once()["upload"] is None                     # backing off, not hammering
    assert (persist / "checkpoint_step_000002.pt").read_bytes() == b"a"


def test_invalid_dataset_id_rejected():
    with pytest.raises(PersistError):
        KaggleDatasetUploader("no-owner-slug")


def test_failed_index_write_is_retried_and_upload_not_lost(tmp_path, monkeypatch):
    cli, store = _fake_kaggle(tmp_path)
    monkeypatch.setenv("KAGGLE_USERNAME", "someone")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist, uploader=KaggleDatasetUploader("someone/shnu-z-test", cli=cli)).open()
    _write(ck / "checkpoint_step_000002.pt", b"a")
    assert m.sync_once()["upload"]["ok"]
    _write(ck / "checkpoint_step_000004.pt", b"b")
    real = m._write_manifest
    monkeypatch.setattr(m, "_write_manifest", lambda: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        m.sync_once()
    monkeypatch.setattr(m, "_write_manifest", real)
    r = m.sync_once()                                          # source unchanged, but work resumes
    assert r["upload"]["ok"]
    assert "checkpoint_step_000004.pt" in (persist / "SHA256SUMS").read_text()
    assert "checkpoint_step_000004.pt" in os.listdir(store / "v1")


def test_untracked_step_file_in_persist_dir_is_recopied(tmp_path):
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist).open()
    _write(ck / "checkpoint_step_000002.pt", b"good")
    (persist / "checkpoint_step_000002.pt").write_bytes(b"torn")   # e.g. left by a crash before verification
    assert m.sync_once()["copied"] == ["checkpoint_step_000002.pt"]
    assert (persist / "checkpoint_step_000002.pt").read_bytes() == b"good"
    assert m.verify()["ok"]


def test_stop_does_not_raise_when_persist_dir_is_gone(tmp_path):
    import shutil
    ck, persist = tmp_path / "ck", tmp_path / "persist"
    m = CheckpointMirror(ck, persist).open()
    shutil.rmtree(persist)
    status = m.stop()
    assert status["errors"]


def test_mirror_for_training_validates_and_runs(tmp_path, monkeypatch):
    from shnu_llm.checkpoint_mirror import mirror_for_training
    ck = tmp_path / "run" / "checkpoints"
    assert mirror_for_training(ck) is None
    with pytest.raises(PersistError):
        mirror_for_training(ck, None, "someone/shnu-a-test")          # dataset without folder
    with pytest.raises(PersistError):
        mirror_for_training(ck, ck)                                    # same folder as the run
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))                          # no ~/.kaggle/kaggle.json
    with pytest.raises(PersistError):
        mirror_for_training(ck, tmp_path / "p0", "someone/shnu-a-test")  # no CLI/credentials
    m = mirror_for_training(ck, tmp_path / "p1", poll_seconds=0.05)
    _write(ck / "checkpoint_step_000002.pt", b"a")
    assert "checkpoint_step_000002.pt" in m.stop()["persisted"]


def test_train_script_refuses_to_start_without_kaggle_credentials(tmp_path):
    import subprocess
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path)}
    cfg = os.path.join(os.path.dirname(__file__), "..", "configs", "smoke.json")
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "scripts", "train.py"),
                        "--config", cfg, "--out-dir", str(tmp_path / "run"),
                        "--persist-dir", str(tmp_path / "persist"),
                        "--persist-kaggle-dataset", "someone/shnu-b-test"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0
    assert "checkpoint persistence" in r.stderr
    assert not (tmp_path / "run").exists()                            # stopped before any work
