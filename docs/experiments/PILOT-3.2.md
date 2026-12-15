# PILOT-3.2: measured training throughput for the scale candidates (protocol)

**Status: PROTOCOL FIXED, NOT RUN.** Written on CPU on 2026-12-14, before any GPU number exists.
The decision rule in section 4 must not be edited once a pilot report exists.

## 1. Purpose
Replace the extrapolated numbers in `docs/SCALE_PLAN.md` with measured ones. Roadmap 3.2's gate is
measured tokens/s, peak VRAM and no NaN, recorded in `docs/`. This is a measurement, not an
experiment: no model is trained beyond a few synthetic steps, and it says nothing about quality.

## 2. Configs
| Config | Layers × d_model (heads) | Params (`expected_param_count`) | Role |
|---|---|---|---|
| `configs/v0.2.json` | 8 × 512 (8) | 33,890,816 | calibration (v0.2.0 architecture) |
| `configs/scale_70m.json` | 12 × 640 (10) | 69,729,920 | stands in for the "65M" scale-plan row |
| `configs/scale_125m.json` | 16 × 768 (12) | 125,559,552 | the roadmap 125M target |

All three use vocab 16,000, block 512, head_dim 64, SwiGLU, tied embeddings. These are candidate
architectures for throughput only. A Phase-3 training recipe would be a separate pre-registration.

## 3. Protocol (`scripts/pilot_throughput.py`, kernel `scripts/kaggle/pilot32_kernel.py`)
- Method: `shnu_llm.benchmark.benchmark_throughput`. It uses a fresh random model and synthetic
  batches, with the real optimizer, AMP, grad-accum and grad-clip. This is the same method behind
  the documented 9,940.6 tok/s v0.2 pilot. Nothing is read or written except the report.
- 64 sequences × 512 tokens per optimizer step (32,768 tokens; v0.2.0 used 16 × 4).
- Micro-batch 16 → 8 → 4 in float16, keeping the first that fits; then that micro-batch is
  re-measured in bfloat16 and in float32. The EXP-006 Kaggle loop ran fp32 at 12,467 tok/s, faster
  than the documented AMP figures, so fp32 is measured too. Best = highest tokens/s with no NaN/Inf.
- 15 steps per measurement, the first 3 excluded from timing. The 34M calibration runs first in the
  same session.
- Hardware: one Nvidia T4 (16 GB), on either host. Both were fixed before any number existed.
  - Private Kaggle kernel pinned to `machine_shape: NvidiaTeslaT4` (free quota).
  - Hugging Face Jobs `t4-small` (paid, $0.40/h per huggingface.co/pricing, checked 2026-12-15;
    60-min hard timeout, so at most $0.40). This needs the owner's approval and pre-paid HF credits.
  The 34M calibration in the same session keeps numbers comparable across hosts. No data inputs
  are needed.
- Estimated GPU time: about 20–35 min. This is an *estimate* from the scale-plan throughput figures
  (about 3.6 / 7.3 / 13.8 s per step for 34M / 70M / 125M), × 15 steps × 3 dtypes, plus setup.
- Projection per config: `T4-hours = params × tokens_per_param / measured tok/s / 3600`. That is
  pure compute: a lower bound, with eval, I/O and session restarts excluded.

## 4. Decision rule (CTO recommendation; fixed now)
Budget **B = 75 T4-hours**, about 2.5 weeks of the ~30 GPU-h/week free Kaggle quota (approximate).
- **R1:** take the largest candidate whose 20 tokens/param run fits in B, and recommend it at
  20 tokens/param.
- **R2:** otherwise, take the largest candidate whose 10 tokens/param run fits in B, and recommend it
  at 10 tokens/param. That is explicitly under-trained relative to compute-optimal.
- **R3:** otherwise, stay at 34M and continue the data/decoding track until a paid GPU budget exists
  (owner option B).

The rule only advises. The compute budget, and any paid GPU, remain owner decisions. Calibration is
reported, not gated: measured 34M tok/s ÷ 9,940.6 (bf16 pilot) and ÷ 8,731.8 (owner brief).

## 5. Gate (roadmap 3.2)
PASS if `pilot.json` reports tokens/s and peak VRAM for every config that fits on the T4, and the
best runs show no NaN/Inf. A config that does not fit at micro-batch 4 is recorded as
"does not fit". That is a result, not a failure.

## 6. How to run
**Hugging Face Jobs** (paid, owner-approved): `python scripts/hf_jobs/pilot32_job.py --commit <sha> --print-spec`
gives the image, flavor, timeout and command. Run it with `hf jobs run` or the HF connector. The report is
printed between `PILOT32_JSON_BEGIN/END` in the job logs (`parse_report`). The bootstrap was validated on
CPU with `--local-smoke`.

**Kaggle** (owner path C, or a cycle once Kaggle credentials exist):
```
python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/pilot32_kernel.py \
    --commit <full sha on GitHub> --owner <kaggle user> --slug shnu-pilot32 --out /tmp/pilot32
kaggle kernels push -p /tmp/pilot32
kaggle kernels status <kaggle user>/shnu-pilot32
kaggle kernels output <kaggle user>/shnu-pilot32 -p <dir>   # -> pilot32/pilot.json
```
