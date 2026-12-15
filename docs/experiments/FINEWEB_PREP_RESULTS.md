# FineWeb-Edu token shards for EXP-010: build record

**Result: target reached.** 2,520,480,434 train tokens (target 2,520,000,000) and 12,385,998 val
tokens, written as uint16 shards with a per-shard sha256.

- Config: `configs/fineweb_prep.json` (FineWeb-Edu `sample-10BT`, ODC-By, revision `87f09149`,
  SHNU tokenizer `1bf9397a…c017`).
- Run: private Kaggle **CPU** kernel `kirancrispy/shnu-fineweb-prep`, code at commit `d771719`.
  No GPU quota used.
- Record: `evaluation/results/fineweb_prep/manifest.json` (sha256 `210c8d83…b4cb`). It is the
  manifest the training kernels read, with every shard's token count and sha256.

| Parquet file | Docs used | Download s | Tokenize s | Fully used |
|---|---|---|---|---|
| `sample/10BT/000_00000.parquet` | 726,000 | 19.6 | 1,206.0 | yes |
| `sample/10BT/001_00000.parquet` | 729,000 | 30.2 | 1,209.1 | yes |
| `sample/10BT/002_00000.parquet` | 657,408 | 32.6 | 1,106.7 | no (stopped at target) |

- Totals: 2,112,408 documents and 10,088,094,788 UTF-8 bytes. The wall time was 3,604.6 s.
- Split: 2,102,032 train docs and 10,376 val docs, which is 4.912 per mille against the 5 per
  mille target. The split is by a hash of the document id, so no document is in both.
- Shards: 26 train shards (25 × 100M tokens plus one of 20,480,434), and 1 val shard. Output size
  is 4.8 GB of the 20 GB Kaggle output limit.
- Measured tokens/byte is **0.25107**, against 0.2481 from the 100-document sample taken before
  the run. That is 1.2% more tokens per byte than the sample suggested; it does not affect any
  registered gate.
- Each downloaded parquet file was checked against its pinned HF LFS sha256 before it was read,
  and deleted after use.
