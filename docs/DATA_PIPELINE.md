# Scale-run data pipeline: on-disk token shards (`shnu-shards/1`)

Roadmap item 3.2b. CPU only; no dataset was downloaded and no model was trained to build it.

## Why
The v0.2 pipeline holds the whole token stream in RAM as an int64 tensor (`PackedDataset`).
WikiText-103 is about 120M tokens, so that was fine. The Phase-3 target is about 2.5B tokens
(`docs/SCALE_PLAN.md`), which as int64 is about **20 GB** of process memory, more than a free
Kaggle or Colab session can spare next to the model. Stored as `uint16`, the same stream is
about **5 GB** on disk and is read through memory maps.

## What it is
| Piece | File |
|---|---|
| Writer, resume, split rule, verification, memory-mapped dataset | `src/shnu_llm/shards.py` |
| CLI (`.jsonl`, `.txt`, or a pinned Hugging Face dataset in streaming mode) | `scripts/tokenize_shards.py` |
| Tests (numpy only) | `tests/test_shards.py` |
| Tests (training loop + CLI with a real tokenizer; need torch / tokenizers) | `tests/test_shards_torch.py` |

Format, one directory per run:
- `train_00000.bin`, `val_00000.bin`, ...: raw little-endian `uint16` token ids (`uint32` when the
  vocabulary has more than 65,536 ids). Each split is `encode(doc) + [eos]` per document, in source
  order, cut every `shard_tokens` tokens (default 100M = 200 MB).
- `shards_manifest.json`: tokenizer sha256, dtype, EOS id, split rule, per-shard token count and
  sha256, totals, skipped-document count, source description (input file hashes or the pinned HF
  revision), and the resume cursor.

### Train/validation split
By a salted blake2b hash of each cleaned document, not by position (`doc_split`). A document goes to
the same split whatever the corpus order or wherever tokenization stopped, and exact duplicates can
never land on both sides. Default 5 per mille (0.5 %) of documents go to validation.

### Resume
Every `--checkpoint-every-docs` documents (default 10,000) the writer saves the unfinished shard
tails and then atomically rewrites the manifest with the number of source documents consumed.
Rerunning the same command skips those documents and continues. Committed shards are re-hashed
before resuming. Any change to tokenizer, vocab, shard size, split rule, token cap, `min_chars` or
source is refused, as is a source that yields fewer documents than the cursor. A finished directory
is never overwritten. The tests crash a run at several points and check that the resumed output is
byte-identical to an uninterrupted run.

### Reading
`ShardedDataset(dir, split, block_size, device, verify="size"|"sha256", tokenizer_sha256=...)` has
the same `get_batch(batch_size, generator)` contract as `PackedDataset`, so `train()` uses it
unchanged. It refuses an incomplete, resized, tampered (with `verify="sha256"`) or foreign-tokenizer
shard set. Windows are drawn uniformly over all start positions in all shards and never cross a
shard boundary. With 100M-token shards that drops fewer than `block_size` start positions per shard.

## Measured on CPU (this container, 4 vCPU, 2026-12-15)
Synthetic ids, not real text, so the tokenizer's own speed is not included:
- Writing 100,000,100 tokens into 20M-token shards: 0.8 s; 200 MB on disk.
- `windows()` for a 64 × 513 batch from those shards: 0.19 ms per batch (200 random batches).
- Peak RSS: 282 MB for the writer process. A reader-only process reached 477 MB after 500 random
  batches over the 200 MB set. That figure includes memory-mapped file pages, which the OS can
  reclaim; it is bounded by the shard size on disk, unlike the int64 tensor.

Command: a scratch script calling `ShardWriter.add` with 100 documents of 1M random ids, then
`ShardedDataset.windows` on random indices (not committed; it measures nothing about model quality).

## How the Phase-3 run would use it
1. Tokenize once on a **CPU** session (no GPU quota): FineWeb-Edu `sample-10BT`, pinned revision
   `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` (the EXP-001 pin), `--max-train-tokens 2500000000`.
   Which tokenizer to use (the v0.2 16k BPE or a new one) belongs in the 3.3 pre-registration.
2. Keep the shard directory as a private Kaggle dataset; check `sha256` once per session start.
3. Train with `ShardedDataset` for both splits. Data order is reproducible from the seeded generator
   and the step number, as in v0.2.

Not done here, and each needs the owner: downloading FineWeb-Edu, uploading shards anywhere, the
3.3 pre-registration, and any GPU time.

## Limits
- No cross-document deduplication in the writer (FineWeb-Edu is deduplicated upstream; a seen-hash
  set over ~10M documents would also need to be persisted for resume).
- The source must yield the same documents in the same order on every run. The CLI therefore
  requires `--hf-revision` for Hugging Face sources and records input-file hashes for local files.
- The output directory is treated as owned by the run: stray `.bin` files and stale partials in it are
  removed at each checkpoint.
