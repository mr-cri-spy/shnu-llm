# PILOT-3.2 results: measured T4 training throughput

**Gate (roadmap 3.2): PASS.** Every config fits on the T4, every run has tokens/s and peak VRAM,
and no run detected NaN/Inf. **Decision rule outcome: R1, 125M at 20 tokens/param** (advice only;
the GPU budget is an owner decision).

- Protocol: `docs/experiments/PILOT-3.2.md` (fixed before this run, not edited).
- Run: private Kaggle kernel `kirancrispy/shnu-pilot32`, Tesla T4 (15.64 GB), torch 2.11.0+cu130,
  code at commit `59afaec`, measured 2026-12-15T14:16:08Z.
- Raw data: `evaluation/results/pilot32/pilot.json` (sha256 `c48a8c2b…74c1`) and
  `evaluation/results/pilot32/kaggle_kernel.log`.
- Method: synthetic random batches, 64 × 512 tokens per optimizer step (micro-batch 16 × 4),
  15 steps with the first 3 excluded. Loss values are meaningless; only speed, VRAM and NaN/Inf are.

## Measured (micro-batch 16 fit for every config, so no fallback was needed)

| Config | Params | fp16 tok/s | bf16 tok/s | fp32 tok/s | Peak VRAM (fp16) |
|---|---|---|---|---|---|
| v0.2 (34M) | 33,890,816 | **40,293.8** | 9,328.1 | 12,484.0 | 4.135 GB |
| scale_70m | 69,729,920 | **20,450.5** | 4,651.3 | 6,261.5 | 6.454 GB |
| scale_125m | 125,559,552 | **12,302.7** | 2,726.9 | 3,770.3 | 9.561 GB |

fp16 is the fastest in every case. Calibration: the measured 34M fp16 rate is 4.053× the documented
v0.2 bf16 pilot (9,940.6 tok/s) and 4.615× the owner-brief figure (8,731.8 tok/s).

## Projections (pure compute, a lower bound: excludes eval, I/O and session restarts)

| Config | 10 tok/param | 20 tok/param |
|---|---|---|
| 34M | 2.3 T4-h | 4.7 T4-h |
| 70M | 9.5 T4-h | 18.9 T4-h |
| **125M** | 28.3 T4-h | **56.7 T4-h** (≈ 1.89 weeks of the ~30 h/week free quota) |

R1 applies because the 125M, 20 tokens/param run (56.7 h) fits the 75 T4-h budget.

## Finding: "auto" dtype was picking emulated bf16 on T4

The T4 (sm_75) has no bf16 hardware, but `torch.cuda.is_bf16_supported()` returns True there (the
run logged `bf16_supported_reported: true`). `resolve_dtype("auto")` relied on that, so "auto" runs
on a T4 trained in bf16 at about ¼ of fp16 speed. The measured bf16 rate at 34M (9,328 tok/s) matches
the documented v0.2 figure (9,940.6), which is consistent with v0.2.0 having trained this way.

Fix (same commit as this report): `utils.native_bf16()` requires compute capability ≥ 8.0, so "auto"
now picks fp16 + GradScaler on T4 and bf16 only on Ampere or newer. Covered by
`tests/test_resolve_dtype.py`.

## What this does and does not show

- It shows throughput, memory headroom and short-run numerical health on synthetic data.
- It does **not** show that fp16 stays stable over a long real run. fp16 uses GradScaler, but a real
  run should log skipped steps and loss spikes.
- 125M at 20 tokens/param needs about 2.51B training tokens. WikiText-103 has about 0.1B, so a
  Phase-3 run needs a larger permissively licensed corpus (FineWeb-Edu is ODC-By; see
  `docs/DATASET.md`) and its tokenization pipeline. That is the next blocker, not compute.
