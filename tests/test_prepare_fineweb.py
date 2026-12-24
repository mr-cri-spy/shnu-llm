"""scripts/prepare_fineweb.py end to end on a local parquet (download replaced by a verified copy)."""
import hashlib
import importlib.util
import json
import os
import shutil
import sys

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
tokenizers = pytest.importorskip("tokenizers")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.tokenizer import train_tokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("prepare_fineweb", os.path.join(ROOT, "scripts", "prepare_fineweb.py"))
PF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PF)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    texts = [f"The quick brown fox {i} jumps over the lazy dog number {i}." for i in range(400)]
    tok_path = str(tmp_path / "tok.json")
    train_tokenizer(iter(texts * 3), 300, tok_path)
    src = tmp_path / "src"
    src.mkdir()
    files = []
    for k in range(2):
        p = src / f"{k:03d}.parquet"
        pq.write_table(pa.table({"id": [f"d{k}-{i}" for i in range(200)], "text": texts[k * 200:(k + 1) * 200]}), p)
        files.append({"path": f"sample/{p.name}", "size": os.path.getsize(p), "sha256": sha(p)})
    cfg = {"dataset": "x/y", "config": "c", "license": "odc-by", "revision": "r" * 40, "files": files,
           "tokenizer_sha256": sha(tok_path), "target_train_tokens": 10 ** 9, "val_per_mille": 100,
           "shard_tokens": 1000}
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))

    def fake_download(url, dest, size, digest, retries=4):
        shutil.copy(src / os.path.basename(url), dest)
        assert os.path.getsize(dest) == size and sha(dest) == digest

    monkeypatch.setattr(PF, "download", fake_download)
    return tmp_path, str(cfg_path), tok_path


def test_end_to_end_all_files(setup):
    tmp, cfg, tok = setup
    out = str(tmp / "out")
    rc = PF.main(["--config", cfg, "--tokenizer", tok, "--out", out, "--tmp", str(tmp / "dl")])
    assert rc == 1                                   # target 1e9 not reached on toy data: reported, not hidden
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["meta"]["docs"] == 400 and m["meta"]["train_docs"] + m["meta"]["val_docs"] == 400
    assert len(m["meta"]["files_used"]) == 2 and not os.listdir(tmp / "dl")    # downloads deleted
    ds = SH.ShardedTokens(out, "train", block_size=16, verify_sha=True)
    assert ds.n_tokens == m["meta"]["train_tokens"]


def test_stops_at_target_and_rejects_wrong_tokenizer(setup):
    tmp, cfg, tok = setup
    out = str(tmp / "out2")
    assert PF.main(["--config", cfg, "--tokenizer", tok, "--out", out, "--tmp", str(tmp / "dl2"),
                    "--target-train-tokens", "500"]) == 0
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["meta"]["reached_target"] and len(m["meta"]["files_used"]) == 1
    other = tmp / "other.json"
    other.write_text(open(tok).read() + " ")
    assert PF.main(["--config", cfg, "--tokenizer", str(other), "--out", str(tmp / "o3"), "--tmp", str(tmp / "d3")]) == 2
