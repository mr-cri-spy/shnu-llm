# SHNU-LLM — Cumulative Progress

Living summary, updated by each autonomous engineering cycle (see `docs/cycles/`).
Every number below is cited to a source; anything not re-measured by a cycle says so.

## Verified stage

**Small-scale research pretraining.** A 34M-parameter decoder-only GPT-style LM trained from
scratch (33,890,816 parameters: 8 layers, 8 heads, d_model 512, block 512, vocab 16,000) — not a
production model. Evidence is the v0.2.0 evaluation record.

## Baseline: v0.2.0 (tag `v0.2.0`)

WikiText-103, 20,000 steps. Source: `docs/EVALUATION_v0.2.0.md` on branches `v0.2.1-eval` and
`v0.3-exp001` (not present on `main`; read with `git show origin/v0.2.1-eval:docs/EVALUATION_v0.2.0.md`).

| Metric | Value |
|---|---|
| Validation loss | 3.175354 |
| Perplexity | 23.9353 |
| Bits per byte | 1.040343 |
| `mean_repeated_ngram_frac` (greedy, 80 tokens) | 0.0963 |

Caveat recorded in the EXP-001 report: v0.2.0 often emitted EOS early, so its repetition metric
is computed over shorter text than a run that fills the 80-token cap.

## Experiment EXP-001 — FAIL on guardrails

Hypothesis: 2x unique data (WikiText-103 + FineWeb-Edu) at the same 20k-step budget beats v0.2.0.
Verdict **FAIL**: BPB 1.091728 (limit 1.06114986) and repetition 0.5956 (limit 0.10593).
It does not replace v0.2.0. Full report: branch `v0.3-exp001`, `docs/EVALUATION_v0.3_EXP-001.md`.
Cause of the repetition is not established by that experiment.

## Roadmap

1. Diagnose EXP-001 repetition (decoding settings vs. data mix) — needs GPU/eval compute.
2. Re-run data-scaling with a guardrail-aware design (owner decision).
3. Longer/larger pretraining once a repeatable free-GPU path exists (`docs/MULTI_PLATFORM_TRAINING.md`).
4. Instruction tuning / product components (voice, WhatsApp, RAG) only after a base model clears guardrails.

## Completed (autonomous cycles, branch `autonomous/dev`)

| Item | Commit |
|---|---|
| Restore lost fix: stable blake2b dedup hash (was per-process salted `hash()`), validated `train_val_split`, `tests/test_data.py` | `4414eab`, `483df34` |
| GitHub Actions CI (`.github/workflows/tests.yml`, CPU torch, pytest) | `2125b4f` |
| `PackedDataset` ValueError on too-short streams; plain-language tiny-corpus exits in `prepare_data.py` / `train.py` (+ tests) | `9143bc0` |
| `generate()` fix: per-row EOS tracking for batch>1 (finished rows were not padded and generation only stopped if all rows hit EOS in the same step); top-p / EOS tests | `8cd1354` |
| This document + first cycle report | see `docs/cycles/` and the PR |

## Blockers

- **No GPU** in the cloud session; any training beyond CPU smoke scale needs the owner's compute.
- **No Kaggle credentials** in the cloud session; Kaggle runs and dataset access need the owner.
- The `datasets` package is not installed in the cloud session, so `scripts/train.py` falls back to Tiny Shakespeare.
