# GPU queue (owner-facing)

Every remaining roadmap item needs a GPU. This page lists the jobs, what each costs, and what is
ready to run. All numbers are **estimates** unless marked measured. Updated 2026-12-15 with the
measured PILOT-3.2 T4 throughput (`docs/experiments/PILOT-3.2_RESULTS.md`).

| Order | Job | State | T4-hours (compute only) | Data inputs |
|---|---|---|---|---|
| ✓ | **PILOT-3.2** throughput at 34M / 70M / 125M | **DONE**: PASS, rule R1 → 125M at 20 tok/param (Kaggle T4, `ff9ccf3`). The HF Jobs variant is not needed. | measured | none |
| 1 | Phase 3.3 scale run, 125M at 20 tok/param (2.51B tokens) | needs a pre-registration **and a ~2.5B-token corpus + tokenization pipeline** (WikiText-103 has ~0.1B) | **56.7** lower bound (measured 12,302.7 tok/s, fp16) | FineWeb-Edu (ODC-By + CommonCrawl ToU), tokenized |
| 2 | EXP-007 label smoothing 0.1 (from-scratch v0.2 recipe) | registered; runner and kernel **not built**; **precision must be pinned** (see below) | 19.5 in bf16 as v0.2.0, or 4.5 in fp16 | v0.2 streams (private Kaggle dataset) |
| 3 | EXP-009 90/10 WikiText/FineWeb-Edu mix (from-scratch) | registered; runner, kernel and FineWeb tokenization **not built**; **precision must be pinned** | 19.5 (bf16) or 4.5 (fp16), plus data prep | v0.2 streams + FineWeb-Edu sample |
| — | EXP-008 paragraph dedup | **VOID**: closed without a run (`EXP-008_RESULTS.md`) | 0 | — |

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

## Recommendation (CTO), updated 2026-12-15
1. ~~First GPU window: PILOT-3.2.~~ Done: PASS, R1 (`docs/experiments/PILOT-3.2_RESULTS.md`).
2. **Next: Phase 3 at 125M, 20 tok/param.** Its blocker is now data, not compute:
   - a ~2.5B-token permissively licensed corpus and its tokenization pipeline;
   - a Phase-3 pre-registration (tokenizer choice, recipe, gates) before any run.
   - Compute is ≈ 56.7 T4-h, a lower bound and about 1.9 weeks of free quota.
3. EXP-007 and EXP-009 come after that, and only with the precision fixed as above (19.5 h each in bf16,
   or a new fp16 two-arm registration at ≈ 9 h). Build their runners only if the owner chooses them.

## How to run a push-ready job
Owner path C, or a cycle once `KAGGLE_USERNAME`/`KAGGLE_KEY` exist (`docs/KAGGLE_SETUP.md`):
```
python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/pilot32_kernel.py \
    --commit <full sha on GitHub> --owner <kaggle user> --slug shnu-pilot32 --out /tmp/pilot32
kaggle kernels push -p /tmp/pilot32          # always private, GPU, T4
kaggle kernels output <kaggle user>/shnu-pilot32 -p <dir>
```
