# EXP-029 — APIGen hand-off: results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✗, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-029.md` / `configs/exp029.json`
(unchanged). 5,000 APIGen hand-off rows lift irrelevance from 0.204 to 0.617 and keep G1 (0.4075), but the model
now answers 115 of 748 held-out glaive call cases in words (no call): held-out exact falls 0.814 → 0.715. This is
§4's second outcome (hand-off competes with real calls): the next step halves the share.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 17 (scriptVersionId 389170375), free T4, 2026-12-28. Wall time
  10,478 s (2.91 GPU-hours). Code `exp029/apigen-handoff` at `760a5308a8f3e16f32654dc857d41d47f2f3a67f`; 70 tests
  passed; `EXP029 DONE rc= 0`. APIGen calls 15,000 (of 22,641 after filters); APIGen hand-off rows 5,000.

## Gates: EXP-029 vs EXP-028 vs EXP-026
| Gate | Rule | EXP-029 | EXP-028 | EXP-026 |
|---|---|---|---|---|
| G1 | simple_python ≥ 0.35 | ✓ **0.4075** | 0.3975 | 0.345 |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.617** (hand-off 0.592) | 0.204 | 0.7625 |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✗ fit 0.83; acc 0.349 | 0.355 | 0.277 |
| G4 | precision ≥ 0.75 | ✗ 0.340 (221/650) | 0.289 | 0.325 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.715** (glaive 0.757, ToolACE 0.297); no-call 0.934 ✓; hand-off 0.980 ✓; false hand-off 0.012 ✓ | 0.814 | 0.804 |
| G6 | rep ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep 0.068; BPB 1.1515 (+0.045) | +0.041 | +0.027 |

Distractor exact 0.739 (EXP-028 0.910).

## What this means
- The contrast works on irrelevance (+0.41) and on glaive no-call (0.880 → 0.934), and simple_python even rises.
- But glaive call cases now often get a plain reply (`no_call` 34 → 115): with 10,000 hand-off/no-call rows against
  about 50,000 calls, the model's threshold to call moved too far.
- BPB is +0.045 of the 0.05 allowance; more tool data per run is close to costing G6.
- Next: EXP-030, `handoff_train` 2,500 (between EXP-028's 0 and EXP-029's 5,000), everything else EXP-029's.
