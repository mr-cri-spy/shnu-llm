# EXP-008 — Result: VOID (pre-run measurement), not run

**Verdict: VOID.** The registration's section 3 pre-run check found that the treatment
`dedup_paragraphs(min_chars=40)` removes **0 paragraphs** from the v0.2.0 record set. Under the
registration, "If 0 paragraphs are removed the experiment is VOID (treatment identical to baseline),
not a pass." No GPU run was made and none should be: the candidate would train on the same stream
as v0.2.0. Registration: `docs/experiments/EXP-008.md` (unchanged). Raw output:
`evaluation/results/exp008/premeasure.json`.

## Measurement (CPU, 2026-12-14)
Command:
`HF_HOME=<scratch> python -I scripts/exp008_premeasure.py --out evaluation/results/exp008/premeasure.json`

It runs the same code path as the v0.2.0 data prep: `prepare_data.acquire("wikitext103")` (HF
`Salesforce/wikitext`, `wikitext-103-raw-v1`, train split, non-streaming), then
`clean_records(min_chars=64)`, then the EXP-008 treatment.

| Quantity | Value |
|---|---|
| HF dataset revision at measurement | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| Raw-text SHA-256 (matches v0.2.0's pinned prefix) | `1f9f77ec26e7477b7bf3c80c72a2e365749731f3b41b81af08ef16d29a4c0c80` |
| Raw non-empty rows | 1,165,029 |
| Removed by `clean_records` as too short (< 64 chars) | 388,622 |
| Removed by `clean_records` as exact duplicate records | 10,298 |
| Records after cleaning (the v0.2.0 record set) | 766,109 |
| Records containing more than one paragraph | **0** |
| Paragraphs removed by `dedup_paragraphs(min_chars=40)` | **0** (0 of 517,846,336 chars) |

## Why it is zero (structural, not a data accident)
Each WikiText-103 row is one line. So every record is exactly one paragraph, and
`clean_records` already drops exact duplicate records (10,298 of them). A paragraph-level exact
dedup over single-paragraph records has nothing left to remove. The measurement covers all records
(train and val), which is an upper bound for the registered train-only treatment.

## Limitations
- **Same input as v0.2.0, verified.** The raw-text SHA-256 of the rebuilt corpus
  (`1f9f77ec26e7477b7bf3c80c72a2e365749731f3b41b…`) matches the v0.2.0 dataset hash prefix pinned in
  `scripts/train_v0_2.py` (`EXPECTED["dataset_sha256_prefix"]`, the same `raw_sha256` quantity that
  `prepare_data.py` writes and `preflight.verify_dataset` checks). So this measurement ran on the
  byte-identical raw corpus that v0.2.0 was built from (fetched at HF revision `b08601e0…`, last modified 2024-01-04).
  Asserted in `tests/test_exp008_premeasure.py`.
- This says nothing about deduplication in general. Exact paragraph dedup is simply a no-op on
  this corpus. Near-duplicate dedup (e.g. MinHash), or dedup of web text such as FineWeb-Edu,
  would each need a new registration. That is not proposed here: WikiText-103 is a curated,
  already-deduplicated corpus, so the expected effect is small.

## Effect on the roadmap
Roadmap item 2.2 is closed as VOID. About 2 T4-hours of GPU quota are not spent on it.
