# GPU queue (owner-facing)

Updated 2026-12-23. All numbers are **estimates** unless marked measured. The critical path is
finishing EXP-010, the 125M base model: every later model job starts from its final checkpoint.

## 1. Now: finish EXP-010 (125M on 2.52B FineWeb-Edu tokens; roadmap 3.3)
Done: 47,371 of 76,900 steps (61.6%) in sessions s1 and r1–r4, about 26.5 Kaggle session-hours
(`docs/experiments/EXP-010_SESSIONS.md`). Val loss 2.9215 at 46k (best 2.8939 at 44k), and every
logged loss is finite.

**Update 2026-12-23 15:00 UTC.** r5 and r6 ran; EXP-010 finished at 76,900 (final val loss 2.752).
Its gate eval: **FAIL on G2/G3 (repetition)**, `docs/experiments/EXP-010_RESULTS.md`. EXP-015 ran next
(1 h 28 min on T4 x2): **FAIL on G3**, `docs/experiments/EXP-015_RESULTS.md`. The table below is history.

| Order | Job | State | T4-hours | Launch |
|---|---|---|---|---|
| 1 | EXP-010 r5, steps 47,371 → ~72,500 | **done** (47,371 → 73,787) | 10.75 (wall cap) | needs Kaggle credentials: the launcher session or the owner; commands in `EXP-010_SESSIONS.md` |
| 2 | EXP-010 r6, → 76,900 | **done** (final val 2.752) | ~2 (from r4's 0.65 steps/s; cap 3.0, the runner stops at 76,900) | same |
| 3 | EXP-010 gate eval (G0–G3) | **done: FAIL (G2, G3)**; ran on T4 x2 in 274 s | **0**: CPU kernel `scripts/kaggle/eval_exp010_kernel.py`. Measured: a 125M forward pass took 0.50 s per 512-token window on 4 CPU threads, so ~3 min for the 400 windows | same |

## 2. Next: jobs that start from the final EXP-010 checkpoint
| Job | State | Compute | Notes |
|---|---|---|---|
| EXP-011 chat SFT, CE vs CE + LLM-JEPA, 3 seeds | registered; runner built (`scripts/run_exp011.py`) | "well under 2 T4-hours for all 6 runs" (registration estimate) | roadmap 4.2 |
| EXP-012 predict-then-retrieve | registered; scorer built | minutes on CPU or one T4 (registration estimate) | needs EXP-011 checkpoints |
| EXP-015 125M → 34M distillation | **ran 2026-12-23: FAIL (G3)**; BPB -0.039 vs control, repetition +0.030 | 1 h 28 min on T4 x2 (measured) | PR #16 |
| EXP-014 Muon + WSD at 34M | draft PR #12 (owner branch), not merged | ~2.9 T4-hours (PR estimate) | does not need EXP-010 |

## 3. Parked or done
| Job | State | T4-hours (compute only) |
|---|---|---|
| EXP-007 label smoothing 0.1 (34M, from scratch) | registered; runner and kernel **not built**; **precision must be pinned** (below) | 19.5 in bf16 as v0.2.0, or 4.5 in fp16 |
| EXP-009 90/10 WikiText/FineWeb-Edu mix (34M, from scratch) | registered; runner and kernel **not built**; **precision must be pinned** | 19.5 (bf16) or 4.5 (fp16), plus data prep |
| EXP-008 paragraph dedup | **VOID**: closed without a run (`EXP-008_RESULTS.md`) | 0 |
| PILOT-3.2 throughput at 34M / 70M / 125M | **DONE**: PASS, rule R1 → 125M at 20 tok/param (Kaggle T4, `ff9ccf3`) | measured |

## Precision confound for EXP-007 / EXP-009 (added 2026-12-15, before any run)
PILOT-3.2 showed T4 "auto" dtype used *emulated* bf16 (9,328 tok/s at 34M vs 40,294 in fp16). So
v0.2.0, trained with "auto", very likely trained in bf16. Since `ff9ccf3`, "auto" picks fp16 on a T4.
Both registrations say "everything else equals `configs/v0.2.json`" (dtype auto). A rerun today would
therefore change **two** variables: the registered one and training precision. To keep the experiment
single-variable, either:
- pin `dtype: "bfloat16"` to match v0.2.0, at 655.36M / 9,328.1 tok/s ≈ **19.5 T4-h** per run; or
- run both arms in fp16 (an fp16 control plus the treatment, ≈ 4.5 T4-h each, ≈ 9 h total). That changes
  the reference from v0.2.0's numbers to the fp16 control, so it needs a **new registration**; the
  existing ones are immutable.

The measured times above supersede the earlier estimates in the next section.

## Cost correction for EXP-007 / EXP-008 / EXP-009
Their registrations say a from-scratch v0.2 rerun costs "~2 T4-hours". That is wrong by roughly
7–10×. The v0.2 recipe is 20,000 steps × 32,768 tokens = **655.36M tokens** (`configs/v0.2.json`;
`docs/TRAINING_PLAN.md`; `docs/MULTI_PLATFORM_TRAINING.md`: "many short free-GPU sessions").

| Throughput source | tok/s | Hours for 655.36M tokens |
|---|---|---|
| EXP-006 Kaggle T4 loop, **measured** (fp32, batch 32, `evaluation/results/exp006/kaggle_kernel.log`) | 12,466.9 | 14.6 |
| v0.2 pilot, bf16 (`docs/TRAINING_PLAN.md`) | 9,940.6 | 18.3 |
| v0.1 report, fp16, same 34M architecture (`docs/FINAL_REPORT.md`) | ~9,400 | 19.4 |
| owner brief | 8,731.8 | 20.8 |

The registrations themselves are left untouched, as registrations are immutable. This table
supersedes their cost line. The gates are unaffected. At about 30 free GPU-hours a week
(approximate), each run is half to two-thirds of a week's quota and needs at least two sessions
with checkpoint resume.

## Recommendation (CTO), updated 2026-12-23
1. ~~**Launch EXP-010 r5 now**, then r6, then the CPU gate eval.~~ Done 2026-12-23 (FAIL on repetition; next is an unlikelihood fine-tune of the 125M, not yet registered, owner decision). That is about 12.6 T4-hours in all,
   inside one week of free quota, and nothing in section 2 can start before it.
2. After a PASS, EXP-011 (SFT, under 2 T4-hours) is the cheapest step to a small chat model.
   EXP-015 comes next if a phone-size model matters.
3. Keep EXP-007 and EXP-009 parked: they tune the 34M WikiText model that EXP-010 replaces.

The 2026-12-15 recommendations are done or superseded: PILOT-3.2 ran, and the 2.5B-token corpus
(`docs/experiments/FINEWEB_PREP_RESULTS.md`) and the Phase-3 registration (EXP-010) exist.

## How to run a push-ready job
Owner path C, or a cycle once `KAGGLE_USERNAME`/`KAGGLE_KEY` exist (`docs/KAGGLE_SETUP.md`). The exact
commands for the current jobs (EXP-010 r5, r6, gate eval) are in `docs/experiments/EXP-010_SESSIONS.md`.
The general shape:
```
python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/pilot32_kernel.py \
    --commit <full sha on GitHub> --owner <kaggle user> --slug shnu-pilot32 --out /tmp/pilot32
kaggle kernels push -p /tmp/pilot32          # always private, GPU, T4
kaggle kernels output <kaggle user>/shnu-pilot32 -p <dir>
```
