# EXP-035 — LoRA rank 64: results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✓, G3 ✓, G4 ✓, G5 ✗, G6 ✓). Registration: `EXP-035.md` / `configs/exp035.json`.
Four times the adapter changed nothing that matters: every number is within the ±0.01 run-to-run noise seen on
EXP-033 (irrelevance 0.771 = EXP-034's, precision 0.774 vs 0.780, held-out exact 0.771 vs 0.779). Adapter size is not
what holds G5 back.

## Run
- Kaggle version 25 (scriptVersionId 390806132), free T4, 2026-12-31, via the launch cell
  (`LAUNCH scripts/kaggle/exp035_kernel.py at 1d0b3958631631bd4f8bbf7e5dd2d13aa909ba1e`). Wall time 11,110 s; 95 tests
  passed; 35.2M trainable parameters; loss 0.95 at step 50, 0.81 at step 1,500. `EXP035 DONE rc= 0`; the end-to-end
  step was skipped because the verdict did not pass, as designed.

## Gates
| Gate | EXP-035 | EXP-034 |
|---|---|---|
| G1 simple_python | ✓ 0.8625 | 0.865 |
| G2 irrelevance | ✓ 0.771 (55 called) | 0.771 |
| G3 multiple | ✓ fit 1.0, acc 0.81 | 0.825 |
| G4 precision | ✓ 0.774 (507/655) | 0.780 |
| G5 | ✗ exact 0.771 (glaive 0.785, ToolACE 0.632); no-call 0.900; hand-off 0.9875; false hand-off 0.019 | exact 0.779 |
| G6 chat repetition | ✓ 0.033 | 0.039 |

Errors: glaive_call no_call 101, handoff 15, wrong_values 27; glaive_no_call called 79; ToolACE wrong_values 18.

## What this means
- G5 has now been 0.77 to 0.82 over five runs. Data size moved it (EXP-032 → EXP-033); rank and the hand-off fill
  moved it the other way or not at all.
- Next: EXP-036 trains on the whole EXP-030 train split (65,056 conversations) with EXP-034's recipe, and adds
  diagnostics that are reported but never gated: samples of the disagreeing cases, and whether a call threshold
  chosen on half the held-out cases would pass G5 on the other half. It waits for the weekly free quota to reset.
