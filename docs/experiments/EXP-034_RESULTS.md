# EXP-034 — near-topic hand-off fills: results

**Verdict: FAIL** (G0 ✓, G1 ✓, **G2 ✓**, G3 ✓, **G4 ✓**, G5 ✗, G6 ✓): six of seven gates pass for the first time.
Registration: `EXP-034.md` / `configs/exp034.json` + `configs/exp034_data.json`. The near-topic fills did what they
were for: BFCL irrelevance 0.688 → **0.771** (called 75 → 55) and precision 0.747 → **0.780**. They cost what the
registration named as the risk: more held-out glaive call cases answered without a call (75 → 105, plus 9 hand-offs),
so held-out exact fell 0.822 → 0.779.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 24 (scriptVersionId 390338748), free T4, 2026-12-30, started by the
  fixed launch cell (`kaggle/next`, `LAUNCH scripts/kaggle/exp034_kernel.py at f5d71cba06679a900ea6196d2d9ee3a72a0216ce`).
  Wall time 10,705 s. `EXP034 DONE rc= 0`. (Version 23 had re-run EXP-033 by mistake; see EXP-033_RESULTS.md.)
- Data: 4,550 hand-offs got a near-topic tool (3,631 glaive/ToolACE, 919 APIGen), 96 kept the random fill; no val
  hand-off changed. Train 48,000, none dropped.

## Gates: EXP-034 vs EXP-033 (two runs)
| Gate | Rule | EXP-034 | EXP-033 (v22 / v23) |
|---|---|---|---|
| G1 | simple_python ≥ 0.35 | ✓ 0.865 | 0.8475 / 0.8575 |
| G2 | irrelevance not a call ≥ 0.75 | ✓ **0.771** (55 called) | 0.688 / 0.696 |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✓ fit 1.0, acc 0.825 | 0.82 / 0.815 |
| G4 | precision ≥ 0.75 | ✓ **0.780** (511/655) | 0.747 / 0.754 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.779** (glaive 0.793, ToolACE 0.645); no-call 0.893 ✓; hand-off 0.99 ✓; false hand-off 0.013 ✓ | exact 0.822 / 0.814 |
| G6 | chat repetition ≤ 0.10593 | ✓ 0.039 | 0.038 |

Errors: glaive_call no_call 105, handoff 9, wrong_values 21, extra_args 13; glaive_no_call called 85; ToolACE call
wrong_values 18; irrelevance called 55.

## What this means
- G2 and G4 now pass with some room; G5 is the last gate, and it has never passed for the fine-tuned model
  (best 0.822). Its failure is mostly one decision: glaive call cases answered in words.
- The model learns the call / no-call line from data (24k → 48k lifted it) but at rank 16 the adapter may be too
  small to hold both lines at once: "decline a near-topic tool" and "call when glaive would call".
- Next: EXP-035 keeps EXP-034's data and changes one variable, the adapter size: LoRA rank 16 → 64 (alpha 32 → 128,
  so the scale stays 2). About 3 GPU-hours, which fits the 4 h left of this week's free Kaggle quota.
