"""Dataset cleaning, tokenized packing, and train/val splitting."""
from __future__ import annotations

import hashlib

import numpy as np
import torch


def clean_text(text: str) -> str:
    """Light normalization suitable for LM pretraining."""
    # normalize newlines, strip carriage returns and null bytes
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text


def clean_records(records, min_chars: int = 1):
    """Filter/clean an iterable of raw text records.

    Removes empty / whitespace-only / too-short records and exact duplicates.
    Returns (kept_list, stats_dict).
    """
    seen = set()
    kept = []
    n_in = n_empty = n_short = n_dup = 0
    for r in records:
        n_in += 1
        if not r or not r.strip():
            n_empty += 1
            continue
        r = clean_text(r)
        if len(r.strip()) < min_chars:
            n_short += 1
            continue
        # stable across processes (builtin hash() is salted per process)
        h = hashlib.blake2b(r.encode("utf-8", "surrogatepass"), digest_size=16).digest()
        if h in seen:
            n_dup += 1
            continue
        seen.add(h)
        kept.append(r)
    stats = dict(records_in=n_in, kept=len(kept),
                 removed_empty=n_empty, removed_short=n_short, removed_dup=n_dup)
    return kept, stats


def build_token_stream(tok, records, eos_id: int):
    """Encode records and concatenate with an EOS between documents."""
    ids = []
    for r in records:
        ids.extend(tok.encode(r).ids)
        ids.append(eos_id)
    return np.array(ids, dtype=np.uint16 if tok.get_vocab_size() < 65536 else np.uint32)


def train_val_split(token_ids: np.ndarray, val_ratio: float = 0.05):
    """Split the token stream into train/val with NO overlap (no leakage)."""
    if not 0 < val_ratio < 1:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")
    n = len(token_ids)
    n_val = int(n * val_ratio)
    if n_val < 1 or n - n_val < 1:
        raise ValueError(
            f"Corpus too small to split: {n} tokens with val_ratio={val_ratio} "
            f"gives {n_val} validation and {n - n_val} train tokens (need >=1 each)."
        )
    return token_ids[:n - n_val], token_ids[n - n_val:]


class PackedDataset:
    """Serves contiguous (block_size+1) windows for causal LM training."""
    def __init__(self, token_ids: np.ndarray, block_size: int, device: str):
        if len(token_ids) < block_size + 2:
            raise ValueError(
                f"Token stream too short for block_size={block_size}: got "
                f"{len(token_ids)} tokens, need at least {block_size + 2}. "
                "Use more data, a smaller block_size, or a smaller val_ratio."
            )
        self.data = torch.from_numpy(token_ids.astype(np.int64))
        self.block_size = block_size
        self.device = device

    def __len__(self):
        return len(self.data) - self.block_size - 1

    def get_batch(self, batch_size: int, generator: torch.Generator):
        ix = torch.randint(len(self), (batch_size,), generator=generator)
        x = torch.stack([self.data[i:i + self.block_size] for i in ix])
        y = torch.stack([self.data[i + 1:i + 1 + self.block_size] for i in ix])
        if self.device == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x, y = x.to(self.device), y.to(self.device)
        return x, y


def dedup_paragraphs(records, min_chars: int = 40):
    """Remove exact-duplicate paragraphs across a corpus (EXP-008 treatment).

    A paragraph is a blank-line-separated block after ``clean_text`` and
    ``strip()``. Only paragraphs with at least ``min_chars`` characters are
    deduplicated (short headings/boilerplate are kept). The first occurrence is
    kept; later occurrences are dropped. Records left with no text are dropped.
    Deterministic and order-preserving. Returns (kept_list, stats_dict).
    """
    seen = set()
    kept = []
    n_par = n_dup_par = n_dup_chars = n_chars = n_dropped_rec = 0
    for r in records:
        out = []
        for p in clean_text(r).split("\n\n"):
            s = p.strip()
            n_par += 1
            n_chars += len(s)
            if len(s) >= min_chars:
                h = hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=16).digest()
                if h in seen:
                    n_dup_par += 1
                    n_dup_chars += len(s)
                    continue
                seen.add(h)
            out.append(p)
        text = "\n\n".join(out)
        if text.strip():
            kept.append(text)
        else:
            n_dropped_rec += 1
    stats = dict(paragraphs_in=n_par, removed_dup_paragraphs=n_dup_par,
                 chars_in=n_chars, removed_dup_chars=n_dup_chars,
                 records_dropped=n_dropped_rec, records_kept=len(kept))
    return kept, stats


def mix_token_streams(streams, weights, total_tokens: int, seed: int = 1337, chunk: int = 512):
    """Deterministically interleave token streams by weight (EXP-009 treatment).

    ``streams`` is a list of 1-D integer numpy arrays, ``weights`` the target
    token fractions (normalised). Each stream is consumed in order, in
    ``chunk``-token blocks, cycling if it is shorter than its quota. A seeded
    RNG decides which stream supplies each block, so the result is reproducible.
    Returns (mixed_array_of_exactly_total_tokens, stats_dict).
    """
    if len(streams) != len(weights) or not streams:
        raise ValueError("streams and weights must be non-empty and equal length")
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    if any(len(s) == 0 for s in streams):
        raise ValueError("empty stream")
    p = np.asarray(weights, dtype="float64")
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    pos = [0] * len(streams)
    taken = [0] * len(streams)
    out, n = [], 0
    while n < total_tokens:
        k = int(rng.choice(len(streams), p=p))
        s = streams[k]
        take = min(chunk, total_tokens - n)
        idx = (pos[k] + np.arange(take)) % len(s)
        out.append(np.asarray(s)[idx])
        pos[k] = (pos[k] + take) % len(s)
        taken[k] += take
        n += take
    mixed = np.concatenate(out)
    return mixed, dict(total=int(n), per_stream=taken,
                       fractions=[t / n for t in taken])
