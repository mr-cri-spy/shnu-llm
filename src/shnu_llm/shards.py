"""Out-of-core token shards for scale-up pretraining (roadmap 3.3 data path).

The v0.2 pipeline keeps the whole token stream in RAM as an int64 tensor
(``PackedDataset``). That is fine for WikiText-103 (~120M tokens) but not for the
Phase-3 target of ~2.5B tokens (about 20 GB as int64). This module writes the
stream once to fixed-size binary shards on disk and serves training windows from
``np.memmap`` views, so RAM use does not grow with the corpus.

Format ``shnu-shards/1`` (one directory):

* ``{split}_{index:05d}.bin`` -- raw little-endian ``uint16`` (``uint32`` when the
  vocabulary has 65,536 or more ids) token ids. Each split is one stream of
  ``encode(doc) + [eos]`` per document, in source order, cut every
  ``shard_tokens`` tokens. Documents may cross a shard boundary.
* ``shards_manifest.json`` -- format, tokenizer hash, dtype, split rule, per-shard
  token count and sha256, totals, and a resume cursor.

Train/validation assignment is by a salted hash of the document text, not by
position. A document always lands in the same split regardless of corpus order
or where tokenization was interrupted, and exact duplicates can never be split
across train and validation.

Tokenization is resumable. Every ``checkpoint_every_docs`` documents the writer
records how many source documents it has consumed and saves the unfinished
shard tails. A rerun over the same deterministic document iterator skips the
consumed documents and produces byte-identical shards.

Training windows never cross a shard boundary. With 100M-token shards that drops
fewer than ``block_size`` start positions per shard, which is negligible.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Iterable, Optional

import numpy as np

FORMAT = "shnu-shards/1"
MANIFEST = "shards_manifest.json"
SPLITS = ("train", "val")
DEFAULT_SPLIT_SALT = "shnu-shards/1"


class ShardError(ValueError):
    """Raised when a shard directory is incomplete, inconsistent or tampered with."""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def token_dtype(vocab_size: int) -> np.dtype:
    """Smallest unsigned dtype that holds every token id."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    return np.dtype("<u2") if vocab_size <= 65536 else np.dtype("<u4")


def doc_split(text: str, val_permille: int, salt: str = DEFAULT_SPLIT_SALT) -> str:
    """Assign a document to ``"train"`` or ``"val"`` from a salted hash of its text.

    ``val_permille`` is the expected validation share in thousandths (5 = 0.5 %).
    """
    if not 0 <= val_permille < 1000:
        raise ValueError(f"val_permille must be in [0, 1000), got {val_permille}")
    h = hashlib.blake2b(text.encode("utf-8", "surrogatepass"),
                        key=salt.encode("utf-8")[:64], digest_size=8).digest()
    return "val" if int.from_bytes(h, "little") % 1000 < val_permille else "train"


def _atomic_write_bytes(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: str, obj: dict) -> None:
    _atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def read_manifest(out_dir: str) -> dict:
    path = os.path.join(out_dir, MANIFEST)
    if not os.path.exists(path):
        raise ShardError(f"no {MANIFEST} in {out_dir}")
    with open(path, "r", encoding="utf-8") as f:
        man = json.load(f)
    if man.get("format") != FORMAT:
        raise ShardError(f"unsupported shard format {man.get('format')!r} (expected {FORMAT})")
    return man


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------

_IDENTITY_KEYS = ("format", "tokenizer_sha256", "vocab_size", "dtype", "eos_id",
                  "shard_tokens", "val_permille", "split_salt", "max_train_tokens",
                  "min_chars", "source")


class ShardWriter:
    """Append documents to a resumable shard directory.

    Use :func:`write_shards` unless you need to drive the writer yourself.
    """

    def __init__(self, out_dir: str, *, tokenizer_sha256: str, vocab_size: int, eos_id: int,
                 shard_tokens: int = 100_000_000, val_permille: int = 5,
                 split_salt: str = DEFAULT_SPLIT_SALT, max_train_tokens: Optional[int] = None,
                 min_chars: int = 1, source: Optional[dict] = None):
        if shard_tokens < 1:
            raise ValueError("shard_tokens must be >= 1")
        if not 0 <= eos_id < vocab_size:
            raise ValueError(f"eos_id {eos_id} outside vocabulary of size {vocab_size}")
        if max_train_tokens is not None and max_train_tokens < 1:
            raise ValueError("max_train_tokens must be >= 1 when set")
        doc_split("", val_permille, split_salt)  # validates val_permille
        self.out_dir = out_dir
        self.dtype = token_dtype(vocab_size)
        self.identity = {
            "format": FORMAT,
            "tokenizer_sha256": tokenizer_sha256,
            "vocab_size": int(vocab_size),
            "dtype": self.dtype.str,
            "eos_id": int(eos_id),
            "shard_tokens": int(shard_tokens),
            "val_permille": int(val_permille),
            "split_salt": split_salt,
            "max_train_tokens": None if max_train_tokens is None else int(max_train_tokens),
            "min_chars": int(min_chars),
            "source": source or {},
        }
        os.makedirs(out_dir, exist_ok=True)
        self.shards: list = []
        self.docs_consumed = 0
        self.docs = {s: 0 for s in SPLITS}
        self.skipped_short = 0
        self.tokens = {s: 0 for s in SPLITS}
        self.buf = {s: [] for s in SPLITS}      # list of np arrays (unflushed tail)
        self.buf_len = {s: 0 for s in SPLITS}
        self.index = {s: 0 for s in SPLITS}
        self.complete = False
        self._resume()

    # -- state -------------------------------------------------------------
    def _resume(self) -> None:
        path = os.path.join(self.out_dir, MANIFEST)
        if not os.path.exists(path):
            return
        man = read_manifest(self.out_dir)
        if man.get("complete"):
            raise ShardError(f"{self.out_dir} already holds a complete shard set; "
                             "use a new output directory")
        for k in _IDENTITY_KEYS:
            if man.get(k) != self.identity[k]:
                raise ShardError(f"cannot resume: {k} differs (manifest {man.get(k)!r}, "
                                 f"now {self.identity[k]!r})")
        # committed shards must still be intact
        for sh in man["shards"]:
            p = os.path.join(self.out_dir, sh["file"])
            if not os.path.exists(p) or os.path.getsize(p) != sh["tokens"] * self.dtype.itemsize \
                    or sha256_path(p) != sh["sha256"]:
                raise ShardError(f"cannot resume: committed shard {sh['file']} is missing or changed")
        self.shards = list(man["shards"])
        self.docs_consumed = man["docs_consumed"]
        self.docs = dict(man["docs"])
        self.tokens = dict(man["tokens"])
        self.skipped_short = man.get("skipped_short", 0)
        for s in SPLITS:
            self.index[s] = sum(1 for sh in self.shards if sh["split"] == s)
            part = man["partials"].get(s)
            if part:
                p = os.path.join(self.out_dir, part["file"])
                if not os.path.exists(p):
                    raise ShardError(f"cannot resume: partial {part['file']} is missing")
                with open(p, "rb") as f:
                    raw = f.read()
                if sha256_bytes(raw) != part["sha256"]:
                    raise ShardError(f"cannot resume: partial {part['file']} changed")
                arr = np.frombuffer(raw, dtype=self.dtype).copy()
                self.buf[s] = [arr]
                self.buf_len[s] = len(arr)

    def _manifest(self, partials: dict) -> dict:
        man = dict(self.identity)
        man.update({
            "complete": self.complete,
            "docs_consumed": self.docs_consumed,
            "docs": dict(self.docs),
            "skipped_short": self.skipped_short,
            "tokens": dict(self.tokens),
            "shards": list(self.shards),
            "partials": partials,
        })
        return man

    def train_budget_reached(self) -> bool:
        cap = self.identity["max_train_tokens"]
        return cap is not None and self.tokens["train"] >= cap

    # -- writing -----------------------------------------------------------
    def _flush_full(self, split: str) -> None:
        n = self.identity["shard_tokens"]
        while self.buf_len[split] >= n:
            data = np.concatenate(self.buf[split]) if len(self.buf[split]) > 1 else self.buf[split][0]
            head, tail = data[:n], data[n:]
            self._write_shard(split, head)
            self.buf[split] = [tail] if len(tail) else []
            self.buf_len[split] = len(tail)

    def _write_shard(self, split: str, arr: np.ndarray) -> None:
        name = f"{split}_{self.index[split]:05d}.bin"
        raw = np.ascontiguousarray(arr, dtype=self.dtype).tobytes()
        _atomic_write_bytes(os.path.join(self.out_dir, name), raw)
        self.shards.append({"split": split, "file": name, "tokens": int(len(arr)),
                            "sha256": sha256_bytes(raw)})
        self.index[split] += 1

    def add(self, text: str, ids) -> Optional[str]:
        """Add one source document (``ids`` = its token ids, without EOS).

        Every call counts as one consumed source document, including documents
        skipped as too short, so the resume cursor matches the source iterator.
        Returns the split the document went to, or ``None`` if it was skipped.
        """
        if self.complete:
            raise ShardError("writer already finalized")
        self.docs_consumed += 1
        if len(text.strip()) < self.identity["min_chars"] or len(ids) == 0:
            self.skipped_short += 1
            return None
        split = doc_split(text, self.identity["val_permille"], self.identity["split_salt"])
        arr = np.empty(len(ids) + 1, dtype=self.dtype)
        ids_arr = np.asarray(ids, dtype=np.int64)
        if ids_arr.min() < 0 or ids_arr.max() >= self.identity["vocab_size"]:
            raise ShardError("token id outside the vocabulary")
        arr[:-1] = ids_arr
        arr[-1] = self.identity["eos_id"]
        self.buf[split].append(arr)
        self.buf_len[split] += len(arr)
        self.docs[split] += 1
        self.tokens[split] += len(arr)
        self._flush_full(split)
        return split

    def checkpoint(self) -> None:
        """Persist the resume point: tails first, manifest last (atomic)."""
        partials = {}
        for s in SPLITS:
            if self.buf_len[s]:
                data = np.concatenate(self.buf[s]) if len(self.buf[s]) > 1 else self.buf[s][0]
                self.buf[s] = [data]
                raw = np.ascontiguousarray(data, dtype=self.dtype).tobytes()
                name = f"{s}.partial.{self.docs_consumed:012d}.bin"
                _atomic_write_bytes(os.path.join(self.out_dir, name), raw)
                partials[s] = {"file": name, "tokens": int(len(data)), "sha256": sha256_bytes(raw)}
        _atomic_write_json(os.path.join(self.out_dir, MANIFEST), self._manifest(partials))
        self._remove_stale(keep={p["file"] for p in partials.values()})

    def finalize(self) -> dict:
        """Write the remaining tails as final (short) shards and mark the set complete."""
        for s in SPLITS:
            if self.buf_len[s]:
                data = np.concatenate(self.buf[s]) if len(self.buf[s]) > 1 else self.buf[s][0]
                self._write_shard(s, data)
                self.buf[s], self.buf_len[s] = [], 0
        if self.tokens["train"] == 0:
            raise ShardError("no training tokens were written")
        self.complete = True
        man = self._manifest({})
        _atomic_write_json(os.path.join(self.out_dir, MANIFEST), man)
        self._remove_stale(keep=set())
        return man

    def _remove_stale(self, keep: set) -> None:
        committed = {sh["file"] for sh in self.shards}
        for name in os.listdir(self.out_dir):
            stale_partial = ".partial." in name and name not in keep
            stale_shard = name.endswith(".bin") and ".partial." not in name and name not in committed
            if stale_partial or stale_shard or name.endswith(".tmp"):
                try:
                    os.remove(os.path.join(self.out_dir, name))
                except OSError:
                    pass


def write_shards(docs: Iterable[str], encode, out_dir: str, *, tokenizer_sha256: str,
                 vocab_size: int, eos_id: int, shard_tokens: int = 100_000_000,
                 val_permille: int = 5, split_salt: str = DEFAULT_SPLIT_SALT,
                 max_train_tokens: Optional[int] = None, min_chars: int = 1,
                 source: Optional[dict] = None, checkpoint_every_docs: int = 10_000,
                 progress=None) -> dict:
    """Tokenize ``docs`` into ``out_dir`` and return the final manifest.

    ``docs`` must yield the same documents in the same order on every call (for
    example a pinned dataset revision read in order). ``encode(text)`` returns a
    sequence of token ids. If ``out_dir`` holds an interrupted run with the same
    settings, the first ``docs_consumed`` documents are skipped and writing
    continues where it stopped.
    """
    w = ShardWriter(out_dir, tokenizer_sha256=tokenizer_sha256, vocab_size=vocab_size,
                    eos_id=eos_id, shard_tokens=shard_tokens, val_permille=val_permille,
                    split_salt=split_salt, max_train_tokens=max_train_tokens,
                    min_chars=min_chars, source=source)
    skip = w.docs_consumed
    since = 0
    seen = 0
    for i, text in enumerate(docs):
        seen = i + 1
        if i < skip:
            continue
        if w.train_budget_reached():
            break
        w.add(text, encode(text))
        since += 1
        if since >= checkpoint_every_docs:
            w.checkpoint()
            since = 0
            if progress is not None:
                progress(w.docs_consumed, dict(w.tokens))
    if seen < skip:
        raise ShardError(f"source yielded {seen} documents but the resume cursor is at {skip}; "
                         "the source is not the one this run started with")
    return w.finalize()


# ---------------------------------------------------------------------------
# verification + reading
# ---------------------------------------------------------------------------

def verify_shards(out_dir: str, level: str = "size") -> dict:
    """Check a shard directory before training.

    ``level="size"`` checks presence and byte size of every shard (fast).
    ``level="sha256"`` also re-hashes every shard (reads all data once).
    Returns the manifest; raises :class:`ShardError` on any problem.
    """
    if level not in ("size", "sha256"):
        raise ValueError("level must be 'size' or 'sha256'")
    man = read_manifest(out_dir)
    if not man.get("complete"):
        raise ShardError(f"shard set in {out_dir} is incomplete (tokenization was interrupted)")
    item = np.dtype(man["dtype"]).itemsize
    totals = {s: 0 for s in SPLITS}
    for sh in man["shards"]:
        p = os.path.join(out_dir, sh["file"])
        if os.path.basename(sh["file"]) != sh["file"]:
            raise ShardError(f"shard path {sh['file']!r} must be a bare file name")
        if not os.path.exists(p):
            raise ShardError(f"missing shard {sh['file']}")
        if os.path.getsize(p) != sh["tokens"] * item:
            raise ShardError(f"shard {sh['file']} has the wrong size")
        if level == "sha256" and sha256_path(p) != sh["sha256"]:
            raise ShardError(f"shard {sh['file']} sha256 mismatch")
        totals[sh["split"]] += sh["tokens"]
    if totals != {s: man["tokens"][s] for s in SPLITS}:
        raise ShardError(f"shard token totals {totals} do not match manifest {man['tokens']}")
    return man


class ShardedDataset:
    """Memory-mapped training windows over one split of a shard directory.

    Drop-in for :class:`shnu_llm.data.PackedDataset` in ``train()``: same
    ``get_batch(batch_size, generator)`` contract, returning int64 ``x`` and the
    one-token-shifted ``y``. Start positions are drawn uniformly over all valid
    windows in all shards of the split.
    """

    def __init__(self, out_dir: str, split: str, block_size: int, device: str = "cpu",
                 verify: str = "size", tokenizer_sha256: Optional[str] = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        man = verify_shards(out_dir, level=verify)
        if tokenizer_sha256 is not None and man["tokenizer_sha256"] != tokenizer_sha256:
            raise ShardError("shards were written with a different tokenizer")
        self.manifest = man
        self.block_size = block_size
        self.device = device
        dtype = np.dtype(man["dtype"])
        self.maps = []
        counts = []
        for sh in man["shards"]:
            if sh["split"] != split or sh["tokens"] < block_size + 1:
                continue
            self.maps.append(np.memmap(os.path.join(out_dir, sh["file"]), dtype=dtype,
                                       mode="r", shape=(sh["tokens"],)))
            counts.append(sh["tokens"] - block_size)
        if not self.maps:
            raise ShardError(f"no {split} shard has at least block_size+1={block_size + 1} tokens")
        self.offsets = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
        self.n_tokens = int(sum(m.shape[0] for m in self.maps))

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def windows(self, ix) -> tuple:
        """Return (x, y) int64 numpy arrays for global window indices ``ix``."""
        ix = np.asarray(ix, dtype=np.int64)
        if ix.size and (ix.min() < 0 or ix.max() >= len(self)):
            raise IndexError("window index out of range")
        shard = np.searchsorted(self.offsets, ix, side="right") - 1
        bs = self.block_size
        x = np.empty((len(ix), bs), dtype=np.int64)
        y = np.empty((len(ix), bs), dtype=np.int64)
        for r, (k, i) in enumerate(zip(shard, ix)):
            start = int(i - self.offsets[k])
            chunk = np.asarray(self.maps[k][start:start + bs + 1], dtype=np.int64)
            x[r], y[r] = chunk[:-1], chunk[1:]
        return x, y

    def get_batch(self, batch_size: int, generator):
        import torch
        ix = torch.randint(len(self), (batch_size,), generator=generator).numpy()
        xn, yn = self.windows(ix)
        x, y = torch.from_numpy(xn), torch.from_numpy(yn)
        if self.device == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y
