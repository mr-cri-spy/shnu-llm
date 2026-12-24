# SFT data plan (Roadmap 4.1) — plan only, nothing trained

Status: **design + tested plumbing**. No SFT run exists; SFT needs the Phase-3 base model (GPU).
A 34M from-scratch model will not become a reliable assistant by SFT; this plan targets the
Phase-3 ~125M model and expects a narrow, simple instruction-follower at best.

## Chat template (`src/shnu_llm/sft.py`)
The 16k tokenizer is frozen, so no new special tokens. Plain-text markers:
`<bos>### System:\n…\n\n### User:\n…\n\n### Assistant:\n…<eos>`.
- Loss only on assistant content + its `<eos>` (everything else `-100`, matches
  `ShnuLM.forward` `ignore_index=-100`). Labels are pre-shifted.
- Over-long conversations are **rejected, never truncated** (a cut turn would lack `<eos>`).
- Tests: `tests/test_sft.py` (13) — masking, shift, multi-turn, padding, role validation,
  loss equals manual CE over unmasked positions.

## Candidate sources (licence re-checked against the dataset card at ingestion time)
| Source | Licence (HF card metadata, verified 2026-12-14: `docs/DATA_LICENCES.md`) | Use |
|---|---|---|
| OpenAssistant oasst1 (English, top-ranked) | Apache-2.0 (rev `fdf72ae0`) | candidate |
| Databricks Dolly-15k | CC BY-SA 3.0 (rev `bdd27f4d`) | candidate (share-alike: derivative model-card obligations) |
| Self-written seed set by owner | owner's choice | candidate |
| Alpaca-style GPT-distilled sets | non-commercial / provider ToS | **excluded** |

Per-source record required before use: name, revision/hash, licence text link, retrieval date,
row count, filter rules. Dataset files are never committed.

## Pre-registered SFT gates (to be copied into the EXP doc before any run)
1. Held-out val SFT loss (assistant tokens only) decreases vs. step 0.
2. Base-capability guardrail: WikiText val BPB regresses by no more than 5% vs. the Phase-3 base.
3. Greedy repetition (`mean_repeated_ngram_frac`) not above the base model's × 1.1.
4. `<eos>` emitted within 256 tokens on ≥ 90% of a fixed 50-prompt suite.
Thresholds are fixed here; they may not change after results exist.

## Blocked on
Phase 3.3 base model (GPU). Owner decision: GPU path (ROADMAP bottom).

## Measured: oasst1 at block 512 (2026-12-16, `scripts/prepare_sft_oasst1.py`)
oasst1 at revision `fdf72ae0` (Apache-2.0, parquet sha256-pinned), English, non-deleted, review-passed
roots, following the best-ranked reply at every level, cut back only at turn boundaries to fit 512 tokens.
Raw counts: `evaluation/results/sft_oasst1/stats.json`. The dataset text is not committed.

| Split | Threads | Kept | Dropped (no fitting prefix) | Cut at a turn boundary | Kept tokens | p50 / p90 kept length |
|---|---|---|---|---|---|---|
| train | 3,482 | 2,827 | 655 | 1,492 | 824,392 | 297 / 467 |
| val | 188 | 156 | 32 | 75 | 45,762 | 303 / 475 |

Full threads are p50 417 / p90 937 tokens, so only 2,149 of 3,482 train threads fit uncut.

**What this means for Phase 4.** 824K assistant-and-context tokens is about 25 optimizer steps at
EXP-010's 32,768 tokens/step, which is small for SFT, and the 512 context is the binding limit.
Options, cheapest first:
1. Add the rank-1 reply as a second thread per root. This uses the same licence and roughly doubles
   the data.
2. Add Dolly-15k. It is mostly single-turn and short, but CC BY-SA 3.0, so the derived model card
   would carry share-alike obligations. This is an owner decision.
3. Extend the context to 1,024 with a short long-context continuation of the base model. This
   costs extra GPU and would need its own registration.
No choice is made here; it belongs in the SFT EXP registration once EXP-010's base exists.
