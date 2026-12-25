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

## EXP-002 — decoding repetition control (run 2026-12-12)

PASS under registered gates via S3 (no-repeat 3-gram), which the registration flags as near-tautological for the metric; repetition penalty 1.2 cut EXP-001 0.5956 → 0.1252 but missed the 0.10593 limit. G0 reproduced 0.0963 / 0.5956 exactly on CPU. EXP-001 still not accepted (BPB). See `docs/experiments/EXP-002_RESULTS.md`.

## EXP-003 — non-tautological repetition re-score (run 2026-12-12)

FAIL: best EXP-001 content-word repetition 0.3279 (penalty 1.2) vs limit 0.2501; EXP-002's S3 pass does not survive. Caveat: length confound (v0.2.0 outputs ~24 tokens vs 85). Follow-up (length-matched / EOS-banned): the gap is driven by stopping behaviour — forced to 80 tokens, v0.2.0 loops as much (0.69 vs 0.72). EXP-001 stays rejected on BPB. See `docs/experiments/EXP-003_RESULTS.md`.

## EXP-004 — unlikelihood fine-tune (run 2026-12-12)

FAIL on the primary gate: long-range repetition (EOS banned) 0.5791 vs control 0.6528 (−11 %, needed −20 %); val loss within 1 % of control. Visibly breaks the copy-loop in samples. Next: scaled GPU run / sequence-level UL. See `docs/experiments/EXP-004_RESULTS.md`.

## EXP-005 — unlikelihood at 10× scale, Kaggle T4 (run 2026-12-12)

FAIL on G1: with LR decay the control itself cut repetition to 0.6105 and UL only reached 0.5867 (−3.9 % vs control). Token-level UL not carried forward. By-product: the decayed control fine-tune beat v0.2.0 on val loss (3.1799 vs 3.1848) and repetition — candidate for a registered EXP-006. 0.78 GPU-h used. See `docs/experiments/EXP-005_RESULTS.md`.

## EXP-006 — v0.2.1 candidate (run 2026-12-12) — PASS

v0.2.0 + 16.4 M-token decayed fine-tune (seed 2026, Kaggle T4): BPB 1.038861 vs 1.040344, harness repetition 0.0225 vs 0.0963, EOS-banned repetition 0.5977 vs 0.6907. All four registered gates pass. Release candidate; tagging/publishing are owner actions. See `docs/experiments/EXP-006_RESULTS.md`.

## Roadmap

**The executable roadmap is now `docs/ROADMAP.md`** (phases 0–5 with measurable gates, owner
decisions). The list below is the earlier summary, kept for history.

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

## Update 2026-12-11T1932Z (see `docs/cycles/2026-12-11T1932Z.md`)

Phase 0(a) done: batch-1 `generate()` is bit-identical to the pre-fix algorithm, so the frozen
v0.2.0 repetition 0.0963 is unaffected. Phase 1 software items 1.1–1.9 landed on
`autonomous/dev` (KV-cache 39.26 → 190.54 tok/s on CPU, random-init v0.2-arch model;
`shnu` CLI; manifest-verifying loader; HTTP server; int8; ONNX; Dockerfile (not built, no
daemon); MODEL_CARD.md; CI eval-regression gate). 105 tests pass. No model-quality number
changed; no v0.2.0 weights were available to the cycle.

## Update 2026-12-11T2020Z (see `docs/cycles/2026-12-11T2020Z.md`)

EXP-002 (decoding-side repetition control) registered with fixed gates, not run (needs the
owner's checkpoints). Decoding controls added to `generate()` (default no-op). Scale plan +
`scripts/estimate_compute.py` (estimates only). 116 tests pass. No model-quality number changed.

## Update 2026-12-12T0020Z (see `docs/cycles/2026-12-12T0020Z.md`)

Roadmap 4.1 done: SFT chat template + assistant-only loss masking (`src/shnu_llm/sft.py`), plan
and pre-registered SFT gates (`docs/SFT_PLAN.md`). 127 tests pass. No model-quality number changed.
All remaining roadmap items need the owner or a GPU.

## Update 2026-12-12T0422Z (see `docs/cycles/2026-12-12T0422Z.md`)

`shnu bundle` added (roadmap 1.10); roadmap Phase 2 IDs reconciled with real EXP-002..005. 149 tests pass. EXP-005 still waiting on GPU/Kaggle credentials. No model-quality number changed.

## Update 2026-12-12T0820Z (see `docs/cycles/2026-12-12T0820Z.md`)

EXP-006 (v0.2.0 + decayed continued CE training, v0.2.1 candidate) registered with fixed gates (BPB ≤ 1.040343, repetition ≤ 0.10593, EOS-banned content_word_rep ≤ 0.6562); NOT RUN, needs GPU. 154 tests pass. No model-quality number changed.

## Update 2026-12-12T1623Z (see `docs/cycles/2026-12-12T1623Z.md`)

Static tests for the EXP-006 runner and Kaggle kernel. 157 tests pass. EXP-006 still NOT RUN (needs GPU/Kaggle credentials). No model-quality number changed.

## Update 2026-12-12T2020Z (see `docs/cycles/2026-12-12T2020Z.md`)

Roadmap reconciled (PR #4-#8 merged; EXP-006 PASS recorded, see `docs/experiments/EXP-006_RESULTS.md`). Added a verified pickle-free loader for safetensors exports (`shnu ... --export`). 169 tests pass. No model-quality number changed. Remaining items need GPU/Kaggle credentials or the owner (v0.2.1 tag/publish).

## 2026-12-13T0020Z
- Added label-smoothing option (default off, bit-identical) and registered EXP-007 (not run, GPU needed). Tests: 171 pass. See `docs/cycles/2026-12-13T0020Z.md`.

## 2026-12-13T0420Z
- Added `data.dedup_paragraphs` and registered EXP-008 exact-paragraph dedup (not run, GPU needed). Tests: 175 pass. See `docs/cycles/2026-12-13T0420Z.md`.
- Added `data.mix_token_streams` and registered EXP-009 90/10 WikiText/FineWeb-Edu mix (not run, GPU needed). Tests: 180 pass. See `docs/cycles/2026-12-13T0821Z.md`.

## Cycle 2026-12-13T1223Z

Added `scripts/preflight_experiments.py` (static readiness check of registered-not-run EXP-007/008/009: OK). 182 tests pass. No training; GPU path still the blocker. See `docs/cycles/2026-12-13T1223Z.md`.

## Cycle 2026-12-13T1620Z
Added fixed safety prompt suite SAFETY-001 and scorer (roadmap 4.3 CPU part); 185 tests pass. No GPU, no model results.

## Cycle 2026-12-13T2020Z
No CPU-achievable roadmap item remained; verified 185 tests pass on a fresh container. No model change. GPU path still the blocker. See `docs/cycles/2026-12-13T2020Z.md`.

## Session 2026-12-14T2153Z (see `docs/cycles/2026-12-14T2153Z.md`)
- **EXP-008 closed VOID without GPU.** Its own pre-run check removes 0 paragraphs, on a corpus verified
  byte-identical to v0.2.0's input. Roadmap 2.2 is closed.
- **Dataset licences verified** against HF card metadata (`docs/DATA_LICENCES.md`). Watch-outs before
  publishing weights: WikiText is dual CC BY-SA 3.0/GFDL and its card prose says 4.0; FineWeb-Edu also
  carries CommonCrawl ToU.
- **Roadmap 3.2 is push-ready**: throughput pilot for 34M/70M/125M on a private T4 kernel, with no data
  inputs and a decision rule fixed in advance. The GPU run is still open.
- **Costed GPU queue** in `docs/GPU_QUEUE.md`. From-scratch reruns (EXP-007/009) cost ≈14.6–20.8 T4-h
  each, not ~2. EXP-005 *was* run (FAIL G1); the recent cycle reports that said otherwise were wrong.
- 206 tests pass. No model-quality number changed.

## Cycle 2026-12-15T0020Z (see `docs/cycles/2026-12-15T0020Z.md`)
Idle cycle: all open roadmap items need a GPU or the owner. 206 tests pass. No model change.

## Cycle 2026-12-15T0420Z (see `docs/cycles/2026-12-15T0420Z.md`)
Idle cycle: all open items need a GPU or the owner. 204 passed, 1 skipped. No model change.

## Cycle 2026-12-15T1620Z (see `docs/cycles/2026-12-15T1620Z.md`)
Idle cycle: all open items need a GPU or the owner (EXP-010 registered, not run). 233 passed, 1 skipped. No model change.

- 2026-12-15T2020Z: idle cycle (no CPU roadmap item); 248 tests pass, CI green at e846205; EXP-010 owner-side restart logged, no results in repo. See `docs/cycles/2026-12-15T2020Z.md`.

- 2026-12-16T0020Z: idle cycle; merged origin/main (PRs #14, #15; resolved a both-tests conflict in tests/test_provenance.py); 257 tests pass. See `docs/cycles/2026-12-16T0020Z.md`.
- 2026-12-16T0820Z: idle cycle; tokenizers 1.0 has no BPE trainer (confirmed), so <1.0 cap stays; 263 tests pass. See `docs/cycles/2026-12-16T0820Z.md`.
- 2026-12-16T1220Z: idle cycle; EXP-011 registered by owner-side commit, not run; 267 passed, 1 skipped. See `docs/cycles/2026-12-16T1220Z.md`.
- 2026-12-16T1620Z: idle cycle; 279 tests pass, CI green at 744f372. See `docs/cycles/2026-12-16T1620Z.md`.
- 2026-12-16T2020Z: idle cycle; 279 tests pass, CI green at 0aac65e. See `docs/cycles/2026-12-16T2020Z.md`.

## 2026-12-17T0420Z
Merged `origin/main` (PR #13 Llama export) into `autonomous/dev`; full suite 292 passed, 1 skipped. No CPU roadmap items open; GPU still the blocker. See `docs/cycles/2026-12-17T0420Z.md`.
- 2026-12-17T1620Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-17T1620Z.md`.
- 2026-12-17T2020Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-17T2020Z.md`.
- 2026-12-18T0020Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-18T0020Z.md`.
- 2026-12-18T1220Z: idle cycle; 275 passed, 6 skipped (optional deps absent); tokenizers 1.0.0 incompatibility noted, pin `<1.0` holds. See `docs/cycles/2026-12-18T1220Z.md`.
- 2026-12-22T1620Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-22T1620Z.md`.
- 2026-12-22T2020Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-22T2020Z.md`.
- 2026-12-23T0020Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-23T0020Z.md`.
- 2026-12-23T0820Z: idle cycle; 292 passed, 1 skipped. See `docs/cycles/2026-12-23T0820Z.md`.
- 2026-12-23T1309Z (owner-requested session): EXP-010 has been stalled at 47,371/76,900 steps since r4 (2026-12-16); r5 never launched. Made r5, r6 and the gate eval push-ready: a two-checkpoint guard in the training kernel and a new CPU-only gate-eval kernel (no GPU quota). Rewrote `docs/GPU_QUEUE.md` to the real queue. Draft PR #16 has one failing test (`configs/exp015.json` lacks `base_recipe`); PR #12 is green. 303 passed, 1 skipped. See `docs/cycles/2026-12-23T1309Z.md`.
- 2026-12-23T1620Z: idle cycle; no Kaggle credentials; 303 passed, 1 skipped, CI green at 0c2ef24. See `docs/cycles/2026-12-23T1620Z.md`.
- 2026-12-24T0020Z: idle cycle; no Kaggle credentials; 288 passed, 5 skipped (optional deps absent), CI green at c5fcd0e. See `docs/cycles/2026-12-24T0020Z.md`.
- 2026-12-24T0423Z: idle cycle; no Kaggle credentials; 320 passed, 1 skipped; main now includes EXP-016..018 and /chat (PR #10, #20 merged). See `docs/cycles/2026-12-24T0423Z.md`.
- 2026-12-24T1620Z: idle cycle; no CPU item available, no Kaggle credentials; suite 320 passed, 1 skipped (cycles/2026-12-24T1620Z.md).
- 2026-12-24T2020Z: idle cycle; no Kaggle credentials; 305 passed, 5 skipped (optional deps absent). See `docs/cycles/2026-12-24T2020Z.md`.
- 2026-12-25T0420Z: idle cycle; no Kaggle credentials; 318 passed, 2 skipped, CI green at e381fd8. See `docs/cycles/2026-12-25T0420Z.md`.
- 2026-12-25T0820Z: idle cycle; no Kaggle credentials; 305 passed, 5 skipped, CI green at 06d2f56. See `docs/cycles/2026-12-25T0820Z.md`.
