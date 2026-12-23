# SHNU-LLM — CTO Roadmap

Executed in order by the 4-hourly autonomous cycles. A cycle picks the **first unticked
item whose prerequisites are met and which needs no owner/GPU action**, finishes it with
tests, ticks the box with the commit hash, and reports in `docs/cycles/`.

Rules for every item: exit gate must be a command whose output is recorded; numbers come
only from commands that were run; thresholds are never changed after results are seen;
no weights/datasets/checkpoints are ever committed.

Legend: **[CPU]** autonomous on CPU · **[GPU]** needs GPU (owner decision, see bottom) ·
**[OWNER]** only the owner can do it.

**GPU order (CTO, 2026-12-23).** Once GPU access exists (for example Kaggle credentials in the
environment), GPU items do **not** follow phase order. Run them in the order of `docs/GPU_QUEUE.md`:
first EXP-010 r5, then r6, then its CPU gate eval (3.3; commands in
`docs/experiments/EXP-010_SESSIONS.md`), then 4.2 (EXP-011). 2.3 and 2.4 are parked.
Never launch a session whose Kaggle slug already exists, and never run two EXP-010 sessions at once.

## Phase 0 — Integrity

- [x] **0a [CPU] generate() fix does not affect frozen v0.2.0 repetition (0.0963).**
  Evidence: `evaluation/evaluate.py` → `evaluate_generation` → `sample_text` builds a
  `[1, T]` prompt (batch size 1). Commit 8cd1354 changed only the per-row EOS handling,
  which for batch 1 reduces to the old `(next_id == eos).all()` stop rule.
  Gate: `pytest tests/test_generate_batch1_parity.py` passes — batch-1 greedy and seeded
  sampled (top-k/top-p) output, including an early-EOS stop, is `torch.equal` to a verbatim
  copy of the pre-fix algorithm; and `sample_text` passes a `(1, T)` tensor.
  Done: `5f2d1ff`.
- [x] **0b [OWNER] Merge PR #4 into `main`.** Done by owner (PRs #4..#8 merged; main = 96ecbdd at 2026-12-12T2020Z).

## Phase 1 — Production software (CPU, autonomous)

All demos here run a **smoke-size model** (tiny random-init config, deterministic seed).
Real v0.2.0 weights live on the owner's Kaggle and are not reachable from cycles; nothing
produced here is evidence about v0.2.0 quality.

- [x] **1.1 KV-cache in `generate()`.** Gate: (a) `pytest` exact-parity test — greedy
  token ids identical and logits `allclose(atol=1e-5)` vs no-cache, incl. GQA config and a
  prompt+generation that crosses `block_size` (falls back to windowed re-encode);
  (b) measured CPU tokens/s before/after recorded in `docs/cycles/` with the command.
  Done: `27a4898`.

- [x] **1.2 Installable package + `shnu` console entry point** (`generate`, `eval`, `info`).
  Gate: `pip install -e .` then `shnu info --help`, `shnu generate --help`, `shnu eval --help`
  exit 0; CLI tests in `pytest`.
  Done: `bef87aa`.

- [x] **1.3 Manifest-verifying inference loader.** Verifies `MANIFEST.json` (sha256 + size
  of every file, checkpoint arch vs config, tokenizer hash) **before** `torch.load`.
  Gate: tests for tampered checkpoint, tampered tokenizer, arch mismatch, missing manifest —
  all refuse to load; clean bundle loads.
  Done: `41bc51e`.

- [x] **1.4 HTTP inference server** (`/health`, `/generate`; max-new-tokens and input-length
  limits, request timeout, JSON errors). Stdlib or FastAPI. Gate: tests cover 200, 400 on
  over-limit input, 422/400 on bad JSON, timeout; no unbounded request body.
  Done: `8ad48e9`.

- [x] **1.5 int8 dynamic quantization.** Gate: logit-parity test (max abs diff and top-1
  agreement vs fp32 on a fixed batch, thresholds written in the test before measuring);
  size (MB) and CPU tokens/s before/after recorded.
  Done: `2b9601d`.

- [x] **1.6 ONNX export.** Gate: `onnxruntime` logits `allclose` to PyTorch (atol stated in
  test); file size and CPU tokens/s recorded.
  Done: `e9b36c9`.

- [x] **1.7 CPU `Dockerfile`** (+ `.dockerignore`, non-root user, healthcheck). Gate:
  `docker build` if a daemon exists, otherwise a lint/static test of the file plus the
  statement "not built in cycle: no docker daemon".
  Done: `50ebc59 (static tests only; image NOT built — no running docker daemon in the cycle container)`.

- [x] **1.8 `MODEL_CARD.md`.** Sections: intended use, training data + licences (WikiText-103
  CC BY-SA 3.0; FineWeb-Edu ODC-By 1.0 — verify against `docs/DATASET.md` before
  publishing), metrics **with source file/commit**, limitations, "research model, not an
  assistant". Gate: every number in the card has a cited source; a test greps the card for
  the required headings.
  Done: `51401c5`.

- [x] **1.9 CI eval-regression gate** on a deterministic smoke model: CI job runs a fixed-seed
  tiny model through the eval harness and compares perplexity/repetition to a committed
  JSON golden with stated tolerances. Gate: job green on `autonomous/dev`; a deliberately
  perturbed model makes the test fail (test included).
  Done: `f19b630`; CI green on `3882666` (run 48859412738).

- [x] **1.10 [CPU] `shnu bundle`**: build a MANIFEST-hashed bundle from a checkpoint + tokenizer
  so owner-supplied weights can enter the verified loader. Gate: `pytest tests/test_cli.py`
  (round-trip verify, refuses overwrite / junk checkpoint / missing file).
  Done: `54ac20d`.

- [x] **1.11 [CPU] Pickle-free verified loader for safetensors exports** (`shnu {info,generate,eval,serve} --export DIR`;
  `inference.verify_export/load_export` check `export_manifest.json` sha256 of weights/config/tokenizer before reading).
  Gate: `pytest tests/test_load_export.py` (clean exact-logit round trip; tampered weights/config, missing manifest,
  missing entry, wrong pin all refuse; CLI generate/info). Done: see cycle 2026-12-12T2020Z.

- [x] **1.12 [CPU] Llama-format export for on-device runtimes** (`scripts/export_llama.py`,
  `src/shnu_llm/llama_compat.py`): Llama names + q/k row permutation (interleaved to half-split RoPE),
  verified against an independent plain-PyTorch Llama forward pass (max abs logit diff ≤ 1e-4).
  Gate: `pytest tests/test_llama_export.py`. Feeds llama.cpp GGUF for phones (`docs/MOBILE.md`);
  the GGUF conversion and on-phone runs are owner steps, not done here.

## Phase 2 — Quality research (designed on CPU, run on GPU)

Each experiment = registration doc (`docs/experiments/EXP-00N.md`) + config + fixed
pass/fail gates, **committed before any run**, EXP-001 style. Single variable per
experiment. Thresholds are never edited after results exist.

- [x] **2.1 [CPU-design, GPU/CPU-run] EXP-002 decoding-side repetition control**
  (repetition penalty / no-repeat-ngram, evaluated on **existing checkpoints**, no
  training). Gate for registration: doc + config + gates merged. Run is cheap (eval only)
  and can be done by the owner on Kaggle or by a cycle once path A/B exists.
> Status note 2026-12-12: the EXP-00N numbers below predate the actual experiments. Actually run:
> EXP-002 (decoding grid, PASS-tautological), EXP-003 (content-word rescore, FAIL), EXP-004
> (unlikelihood fine-tune, FAIL on G1), EXP-005 registered, awaiting GPU (Kaggle credentials absent).
> Items below are renamed "Q-" to avoid clashing with those IDs.
- [x] **2.1b [GPU-run] EXP-006 v0.2.1 candidate** (v0.2.0 + decayed continued CE training; EXP-005 by-product).
  Registered `8df4725`, run by the owner-side Kaggle kernel: PASS G0-G3 (`docs/experiments/EXP-006_RESULTS.md`, commit `fd480b3`;
  BPB 1.038861 vs 1.040343, repetition 0.0225). v0.2.1 tag/publish are owner actions (5.1/5.2).
- [x] **2.2 Q-dedup: deduplication** of the training stream (single variable). Registered as EXP-008 (`docs/experiments/EXP-008.md`, `configs/exp008.json`, `data.dedup_paragraphs` + tests) in cycle 2026-12-13T0420Z.
  **Closed VOID without a GPU run (2026-12-14):** the registration's own section-3 CPU pre-run check removes 0 paragraphs
  (WikiText-103 rows are single paragraphs; v0.2.0's record-level dedup already removed 10,298 exact duplicates).
  `docs/experiments/EXP-008_RESULTS.md`, `evaluation/results/exp008/premeasure.json`, `scripts/exp008_premeasure.py`.
- [ ] **2.3 [GPU, PARKED] Q-ls: label smoothing** (single variable). **Parked 2026-12-23:** it tunes the 34M WikiText model that EXP-010 replaces; do not build
  or run it before EXP-010 is finished and evaluated (`docs/GPU_QUEUE.md` §3). Registered as EXP-007 (`docs/experiments/EXP-007.md`, `configs/exp007.json`, `train(label_smoothing=)` option + tests) in cycle 2026-12-13T0020Z; run needs GPU, still open. Cost correction: a from-scratch v0.2-recipe run is ≈14.6–20.8 T4-h, not ~2 h (`docs/GPU_QUEUE.md`); runner/kernel not built (owner decision).
- [ ] **2.4 [GPU, PARKED] Q-mix: data-mix ratio** (WikiText vs FineWeb-Edu; informed by EXP-001
  FAIL, repetition 0.5956 vs limit 0.10593, cause not established). Registered as EXP-009 (`docs/experiments/EXP-009.md`, `configs/exp009.json`, `data.mix_token_streams` + tests) in cycle 2026-12-13T0821Z; run needs GPU, still open. Cost correction: a from-scratch v0.2-recipe run is ≈14.6–20.8 T4-h, not ~2 h (`docs/GPU_QUEUE.md`); runner/kernel not built (owner decision).
  **Parked 2026-12-23:** same reason as 2.3; not before EXP-010 is finished and evaluated.

## Phase 3 — Scale (GPU REQUIRED, owner decision)

Target: ~125M-parameter model on FineWeb-Edu-class data at ~20 tokens/param ≈ 2.5B tokens.

Compute estimate (**estimate, not measurement**):
- Input: 8,731.8 tokens/s at 33,890,816 params on one T4 (v0.2.0 throughput as supplied by
  the owner brief; the repo docs themselves show 9,940.6 tok/s v0.2 pilot (bf16) and ~9,400 tok/s
  from the v0.1 run (same 34M architecture, fp16) — `docs/TRAINING_PLAN.md`, `docs/FINAL_REPORT.md`;
  measured on Kaggle T4 in EXP-006: 12,466.9 tok/s, fp32 batch 32 — `docs/GPU_QUEUE.md`).
- Assumption: throughput ∝ 1/params (FLOPs/token ≈ 6N), same precision and efficiency;
  ignores the attention term and any change in utilisation/memory limits (a 125M model at
  block 512 may need a smaller micro-batch or gradient checkpointing, which would be
  slower). So this is a **lower bound on time**.
- 8,731.8 × 33.89M / 125M ≈ 2,367 tokens/s → 2.5e9 / 2,367 ≈ 1.06e6 s ≈ **293 T4-hours**.
- Free Kaggle quota ≈ 30 GPU-h/week (approximate; Kaggle may change it) → ≈ **9.8 weeks**
  of the whole quota, with checkpoint/resume across ≥ 60 sessions of ≤ ~5 h.
  Not attractive on free quota; a cheaper first step is a 60–70M model or fewer tokens.
- Sensitivity: using 9,940.6 tok/s instead gives ≈ 258 T4-h (≈ 8.6 weeks).

- [x] **3.1 [CPU] Scale plan doc** with config candidates (params, tokens, T4-h) and the
  above estimate re-derived by a script (`scripts/estimate_compute.py`) with unit test.
  Done: `5cf6941` (`docs/SCALE_PLAN.md`).
- [x] **3.2 [GPU] Throughput pilot at 125M** (measured replaces the estimate). Gate: measured
  tokens/s, peak VRAM, no NaN, recorded in `docs/`.
  **Push-ready (2026-12-14):** protocol + pre-fixed decision rule `docs/experiments/PILOT-3.2.md`,
  `configs/scale_70m.json`/`scale_125m.json`, `scripts/pilot_throughput.py`, private T4 kernel
  `scripts/kaggle/pilot32_kernel.py` (no data inputs) built by `scripts/kaggle/make_kernel_dir.py`.
  **Done 2026-12-15 (PASS):** fp16 tok/s 40,293.8 / 20,450.5 / 12,302.7 for 34M / 70M / 125M on T4; rule R1 → 125M at
  20 tok/param = 56.7 T4-h lower bound. Found and fixed "auto" picking emulated bf16 on T4 (4.3× slower).
  `docs/experiments/PILOT-3.2_RESULTS.md`.
- [ ] **3.3 [GPU] 125M pretraining run**; gate = pre-registered val-loss/BPB and repetition
  limits vs the best small model.
  **In progress (EXP-010, `docs/experiments/EXP-010.md`):** 47,371 of 76,900 steps (61.6%) after r4
  (2026-12-16); val loss 2.9215 at 46k. **Update 2026-12-23:** r5 and r6 ran; training finished at 76,900
  (val 2.752); gate eval **FAIL on G2/G3 (repetition)**, `docs/experiments/EXP-010_RESULTS.md`. Earlier text:
  r5 (10.75 h) and r6 (~2 h) were push-ready;
  the gate eval is a CPU kernel (`scripts/kaggle/eval_exp010_kernel.py`). Commands (2026-12-23):
  `docs/experiments/EXP-010_SESSIONS.md`.

## Phase 4 — Instruction tuning (GPU)

- [x] **4.1 [CPU] SFT data plan:** permissively licensed instruction sets only (licence
  recorded per source), chat template, loss-masking tests.
  Done: `fde215d` (`docs/SFT_PLAN.md`, `src/shnu_llm/sft.py`, 13 tests; licences unverified — no dataset access in cycle).
- [ ] **4.2 [GPU] SFT run** on the Phase-3 model → small chat-capable model.
- [ ] **4.3 [GPU/CPU] Eval + safety checks** (CPU part done: `evaluation/suites/safety_001.json`, `shnu_llm/safety_suite.py`, cycle 2026-12-13T1620Z; model run still open): fixed prompt suite incl. refusal/harm probes,
  recorded outputs, pre-registered pass criteria.

## Phase 5 — Release (owner approval only)

- [ ] **5.1 [OWNER]** versioned release (tag, notes) — cycles never touch tags/releases.
- [ ] **5.2 [OWNER]** weight publishing (e.g. Hugging Face) with `MODEL_CARD.md` and manifest.

## Owner decisions blocking progress

1. **GPU compute path** (blocks Phase 2 runs, 3, 4):
   - **A.** Add Kaggle API credentials as cloud-environment variables so cycles can run
     **private** Kaggle kernels via `kaggle kernels push` (kernels and datasets must be
     private). Cost: free (~30 GPU-h/week, approximate).
   - **B.** A paid GPU budget — owner names the amount (and provider).
   - **C.** Owner runs the launchers manually (slowest).
   - **Current state (2026-12-23):** EXP-010 sessions r3–r4 were launched by a Claude cloud session
     that had Kaggle access at the time (`docs/experiments/EXP-010_SESSIONS.md`). That session has been idle
     since 2026-12-17. **Update 2026-12-23:** r5, r6, the gate eval and EXP-015 were launched from the owner's
     own browser (option C with Claude driving it). Scheduled cycles still have no Kaggle credentials.
2. ~~**Merge PR #4** into `main`~~ Done (PRs #4–#8 merged by 2026-12-12).
3. **Enable branch protection on `main`** (require PR + passing CI; no force-push).
