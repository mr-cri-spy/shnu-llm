"""Out-of-core token shards (src/shnu_llm/shards.py): writer, resume, split, verify, windows."""
import json
import os

import numpy as np
import pytest

from shnu_llm.shards import (
    MANIFEST, ShardError, ShardWriter, ShardedDataset, doc_split, read_manifest,
    token_dtype, verify_shards, write_shards,
)

VOCAB = 300
EOS = 3
TOK_SHA = "0" * 64


def encode(text):
    # deterministic stand-in tokenizer: one id per character, never the EOS id
    return [4 + (ord(c) % (VOCAB - 4)) for c in text]


def corpus(n=400, seed=0):
    rng = np.random.default_rng(seed)
    words = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "tau"]
    return [" ".join(rng.choice(words, size=int(rng.integers(3, 40)))) + f" #{i}"
            for i in range(n)]


def write(out, docs, **kw):
    args = dict(tokenizer_sha256=TOK_SHA, vocab_size=VOCAB, eos_id=EOS, shard_tokens=1000,
                val_permille=100, checkpoint_every_docs=37)
    args.update(kw)
    return write_shards(iter(docs), encode, str(out), **args)


def read_split(out, split):
    man = read_manifest(str(out))
    parts = [np.fromfile(os.path.join(out, sh["file"]), dtype=np.dtype(man["dtype"]))
             for sh in man["shards"] if sh["split"] == split]
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def expected_stream(docs, split, val_permille=100):
    ids = []
    for d in docs:
        if doc_split(d, val_permille) == split:
            ids.extend(encode(d))
            ids.append(EOS)
    return np.asarray(ids, dtype=np.int64)


def test_round_trip_matches_reference_stream(tmp_path):
    docs = corpus()
    man = write(tmp_path / "s", docs)
    assert man["complete"] and man["docs_consumed"] == len(docs)
    for split in ("train", "val"):
        got = read_split(tmp_path / "s", split).astype(np.int64)
        assert np.array_equal(got, expected_stream(docs, split))
        assert man["tokens"][split] == len(got)
    # every shard except the last of each split is exactly shard_tokens long
    for split in ("train", "val"):
        sizes = [sh["tokens"] for sh in man["shards"] if sh["split"] == split]
        assert all(s == 1000 for s in sizes[:-1]) and 0 < sizes[-1] <= 1000
    assert man["docs"]["train"] + man["docs"]["val"] == len(docs)


def test_deterministic_across_runs(tmp_path):
    docs = corpus()
    a = write(tmp_path / "a", docs)
    b = write(tmp_path / "b", docs, checkpoint_every_docs=5)  # checkpoint cadence must not matter
    assert [s["sha256"] for s in a["shards"]] == [s["sha256"] for s in b["shards"]]


class Boom(RuntimeError):
    pass


def crashing(docs, at):
    for i, d in enumerate(docs):
        if i == at:
            raise Boom
        yield d


@pytest.mark.parametrize("crash_at", [1, 36, 37, 38, 150, 399])
def test_resume_after_crash_is_byte_identical(tmp_path, crash_at):
    docs = corpus()
    ref = write(tmp_path / "ref", docs)
    out = tmp_path / "r"
    with pytest.raises(Boom):
        write_shards(crashing(docs, crash_at), encode, str(out), tokenizer_sha256=TOK_SHA,
                     vocab_size=VOCAB, eos_id=EOS, shard_tokens=1000, val_permille=100,
                     checkpoint_every_docs=37)
    # a stray uncommitted shard and a stale partial must not leak into the result
    (out / "train_00099.bin").write_bytes(b"\x01\x02")
    (out / "train.partial.000000000001.bin").write_bytes(b"\x03\x04")
    man = write(out, docs)
    assert [s["sha256"] for s in man["shards"]] == [s["sha256"] for s in ref["shards"]]
    assert man["tokens"] == ref["tokens"] and man["docs"] == ref["docs"]
    leftovers = [n for n in os.listdir(out) if ".partial." in n or n.endswith(".tmp")]
    assert leftovers == [] and not (out / "train_00099.bin").exists()


def test_resume_refuses_changed_settings_complete_set_and_short_source(tmp_path):
    docs = corpus()
    out = tmp_path / "r"
    with pytest.raises(Boom):
        write_shards(crashing(docs, 100), encode, str(out), tokenizer_sha256=TOK_SHA,
                     vocab_size=VOCAB, eos_id=EOS, shard_tokens=1000, val_permille=100,
                     checkpoint_every_docs=37)
    with pytest.raises(ShardError, match="val_permille"):
        write(out, docs, val_permille=50)
    with pytest.raises(ShardError, match="tokenizer_sha256"):
        write(out, docs, tokenizer_sha256="f" * 64)
    with pytest.raises(ShardError, match="resume cursor"):
        write(out, docs[:10])
    write(out, docs)
    with pytest.raises(ShardError, match="complete"):
        write(out, docs)


def test_resume_refuses_tampered_committed_shard(tmp_path):
    docs = corpus()
    out = tmp_path / "r"
    with pytest.raises(Boom):
        write_shards(crashing(docs, 300), encode, str(out), tokenizer_sha256=TOK_SHA,
                     vocab_size=VOCAB, eos_id=EOS, shard_tokens=1000, val_permille=100,
                     checkpoint_every_docs=37)
    p = out / "train_00000.bin"
    raw = bytearray(p.read_bytes())
    raw[0] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(ShardError, match="changed"):
        write(out, docs)


def test_split_is_by_content_and_leak_free():
    docs = corpus(2000)
    splits = [doc_split(d, 100) for d in docs]
    frac = splits.count("val") / len(docs)
    assert 0.07 < frac < 0.13
    # same text -> same split, independent of position; a different salt reshuffles
    assert all(doc_split(d, 100) == s for d, s in zip(reversed(docs), reversed(splits)))
    assert [doc_split(d, 100, salt="other") for d in docs] != splits
    assert all(doc_split(d, 0) == "train" for d in docs)
    with pytest.raises(ValueError):
        doc_split("x", 1000)


def test_duplicates_never_cross_splits(tmp_path):
    docs = corpus(200) * 3
    write(tmp_path / "s", docs)
    train = read_split(tmp_path / "s", "train")
    val = read_split(tmp_path / "s", "val")
    for d in set(docs):
        ids = np.asarray(encode(d))
        in_val = doc_split(d, 100) == "val"
        target, other = (val, train) if in_val else (train, val)
        assert len(target) >= len(ids)
        assert _contains(target, ids) and not _contains(other, ids)


def _contains(hay, needle):
    hay = np.asarray(hay, dtype=np.int64)
    if len(hay) < len(needle):
        return False
    win = np.lib.stride_tricks.sliding_window_view(hay, len(needle))
    return bool((win == needle).all(axis=1).any())


def test_min_chars_and_max_train_tokens(tmp_path):
    docs = ["x", "  ", "a long enough document"] * 50 + corpus()
    man = write(tmp_path / "s", docs, min_chars=5, val_permille=0, max_train_tokens=3000)
    assert man["skipped_short"] == 100
    assert 3000 <= man["tokens"]["train"] < 3000 + 300  # stops after the doc that crosses the cap
    assert man["docs_consumed"] < len(docs)


def test_token_dtype_and_vocab_checks(tmp_path):
    assert token_dtype(16000) == np.dtype("<u2")
    assert token_dtype(65536) == np.dtype("<u2")
    assert token_dtype(65537) == np.dtype("<u4")
    big = write(tmp_path / "big", corpus(50), vocab_size=70000)
    assert big["dtype"] == "<u4"
    assert np.array_equal(read_split(tmp_path / "big", "train").astype(np.int64),
                          expected_stream(corpus(50), "train"))
    with pytest.raises(ValueError):
        ShardWriter(str(tmp_path / "bad"), tokenizer_sha256=TOK_SHA, vocab_size=10, eos_id=10)
    w = ShardWriter(str(tmp_path / "w"), tokenizer_sha256=TOK_SHA, vocab_size=10, eos_id=3)
    with pytest.raises(ShardError, match="vocabulary"):
        w.add("hello", [1, 2, 99])


def test_verify_detects_problems(tmp_path):
    out = tmp_path / "s"
    write(out, corpus())
    assert verify_shards(str(out), "sha256")["complete"]
    p = out / "train_00001.bin"
    raw = bytearray(p.read_bytes())
    raw[10] ^= 0xFF
    p.write_bytes(bytes(raw))
    verify_shards(str(out), "size")  # same size: only the hash check can see it
    with pytest.raises(ShardError, match="sha256"):
        verify_shards(str(out), "sha256")
    p.write_bytes(bytes(raw[:-2]))
    with pytest.raises(ShardError, match="wrong size"):
        verify_shards(str(out), "size")
    p.unlink()
    with pytest.raises(ShardError, match="missing"):
        verify_shards(str(out), "size")


def test_verify_refuses_incomplete_and_foreign_paths(tmp_path):
    out = tmp_path / "r"
    with pytest.raises(Boom):
        write_shards(crashing(corpus(), 100), encode, str(out), tokenizer_sha256=TOK_SHA,
                     vocab_size=VOCAB, eos_id=EOS, shard_tokens=1000, val_permille=100,
                     checkpoint_every_docs=37)
    with pytest.raises(ShardError, match="incomplete"):
        verify_shards(str(out))
    done = tmp_path / "d"
    write(done, corpus())
    man = json.loads((done / MANIFEST).read_text())
    man["shards"][0]["file"] = "../escape.bin"
    (done / MANIFEST).write_text(json.dumps(man))
    with pytest.raises(ShardError, match="bare file name"):
        verify_shards(str(done))


def test_dataset_windows_are_memmapped_slices(tmp_path):
    out = tmp_path / "s"
    docs = corpus()
    man = write(out, docs)
    bs = 64
    ds = ShardedDataset(str(out), "train", block_size=bs, verify="sha256",
                        tokenizer_sha256=TOK_SHA)
    assert all(isinstance(m, np.memmap) for m in ds.maps)
    train_sizes = [sh["tokens"] for sh in man["shards"]
                   if sh["split"] == "train" and sh["tokens"] >= bs + 1]
    assert len(ds) == sum(n - bs for n in train_sizes)
    # every global index maps to the right slice of the right shard, x/y shifted by one
    shards = [np.fromfile(os.path.join(out, sh["file"]), dtype="<u2").astype(np.int64)
              for sh in man["shards"] if sh["split"] == "train" and sh["tokens"] >= bs + 1]
    ref = []
    for s in shards:
        for start in range(len(s) - bs):
            ref.append(s[start:start + bs + 1])
    ix = np.arange(len(ds))
    x, y = ds.windows(ix)
    ref = np.stack(ref)
    assert x.dtype == np.int64 and np.array_equal(x, ref[:, :-1]) and np.array_equal(y, ref[:, 1:])
    with pytest.raises(IndexError):
        ds.windows([len(ds)])
    with pytest.raises(ShardError, match="different tokenizer"):
        ShardedDataset(str(out), "train", block_size=bs, tokenizer_sha256="f" * 64)
    with pytest.raises(ShardError, match="block_size"):
        ShardedDataset(str(out), "val", block_size=10_000)
