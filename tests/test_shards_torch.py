"""ShardedDataset inside the real training loop, and the tokenize_shards.py CLI."""
import importlib.util
import json
import math
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import shnu_llm as S  # noqa: E402
from shnu_llm.data import clean_text  # noqa: E402
from shnu_llm.shards import ShardedDataset, doc_split, read_manifest, write_shards  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOCAB, EOS = 300, 3


def _encode(text):
    return [4 + (ord(c) % (VOCAB - 4)) for c in text]


def _corpus(n=300):
    rng = np.random.default_rng(1)
    words = ["red", "green", "blue", "cyan", "magenta", "yellow"]
    return [" ".join(rng.choice(words, size=int(rng.integers(5, 50)))) for _ in range(n)]


@pytest.fixture()
def shard_dir(tmp_path):
    out = tmp_path / "shards"
    write_shards(iter(_corpus()), _encode, str(out), tokenizer_sha256="0" * 64,
                 vocab_size=VOCAB, eos_id=EOS, shard_tokens=2000, val_permille=100,
                 checkpoint_every_docs=50)
    return str(out)


def test_get_batch_contract_and_determinism(shard_dir):
    ds = ShardedDataset(shard_dir, "train", block_size=32)
    g1 = torch.Generator().manual_seed(5)
    g2 = torch.Generator().manual_seed(5)
    x1, y1 = ds.get_batch(8, g1)
    x2, y2 = ds.get_batch(8, g2)
    assert x1.shape == (8, 32) and y1.shape == (8, 32)
    assert x1.dtype == torch.int64 and y1.dtype == torch.int64
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
    assert int(x1.max()) < VOCAB


def test_train_loop_runs_on_shards(shard_dir, tmp_path):
    cfg = S.ShnuConfig(vocab_size=VOCAB, n_layers=1, n_heads=2, d_model=32, block_size=32,
                       batch_size=4, max_steps=4, warmup_steps=1, eval_interval=1000,
                       eval_iters=2, checkpoint_interval=1000, log_interval=1000,
                       out_dir=str(tmp_path / "run"), dtype="float32")
    torch.manual_seed(0)
    model = S.ShnuLM(cfg)
    datasets = {"train": ShardedDataset(shard_dir, "train", cfg.block_size),
                "val": ShardedDataset(shard_dir, "val", cfg.block_size)}
    res = S.train(model, datasets, cfg, "cpu", verbose=False)
    assert res["steps"] == 4 and math.isfinite(res["final_val_loss"])
    assert os.path.exists(tmp_path / "run" / "checkpoints" / "checkpoint_latest.pt")


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "tokenize_shards", os.path.join(ROOT, "scripts", "tokenize_shards.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_jsonl_round_trip_with_real_tokenizer(tmp_path):
    pytest.importorskip("tokenizers")
    docs = [f"document number {i}: " + "the quick brown fox jumps over the lazy dog. " * (1 + i % 4)
            for i in range(120)]
    tok_path = tmp_path / "tok" / "shnu_bpe.json"
    tok = S.train_tokenizer(iter(docs), 400, str(tok_path))
    src = tmp_path / "corpus.jsonl"
    src.write_text("".join(json.dumps({"text": d}) + "\n" for d in docs), encoding="utf-8")
    out = tmp_path / "shards"
    cli = _load_cli()
    args = ["--tokenizer", str(tok_path), "--jsonl", str(src), "--out", str(out),
            "--shard-tokens", "500", "--val-permille", "100", "--min-chars", "10",
            "--checkpoint-every-docs", "7"]
    assert cli.main(args) == 0
    man = read_manifest(str(out))
    assert man["complete"] and man["source"]["kind"] == "jsonl"
    assert man["source"]["files"][0]["sha256"] == S.sha256_file(str(src))
    assert man["tokenizer_sha256"] == S.sha256_file(str(tok_path))
    eos = tok.token_to_id("<eos>")
    ids = np.concatenate([np.fromfile(out / sh["file"], dtype="<u2")
                          for sh in man["shards"] if sh["split"] == "train"]).tolist()
    # split the stream on EOS and decode: the train documents come back in order
    got, cur = [], []
    for t in ids:
        if t == eos:
            got.append(tok.decode(cur))
            cur = []
        else:
            cur.append(t)
    want = [clean_text(d) for d in docs if doc_split(clean_text(d), 100) == "train"]
    assert got == want
    with pytest.raises(SystemExit, match="complete"):
        cli.main(args)


def test_cli_requires_pinned_hf_revision(tmp_path):
    pytest.importorskip("tokenizers")
    tok_path = tmp_path / "tok" / "t.json"
    S.train_tokenizer(iter(["abc def ghi"] * 10), 300, str(tok_path))
    with pytest.raises(SystemExit, match="hf-revision"):
        _load_cli().main(["--tokenizer", str(tok_path), "--hf-dataset", "some/dataset",
                          "--out", str(tmp_path / "o")])
