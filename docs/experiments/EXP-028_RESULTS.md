# EXP-028 — APIGen data: results

**Verdict: FAIL** (G0 ✓, **G1 ✓**, G2 ✗, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-028.md` / `configs/exp028.json`
(unchanged). The first run to pass G1: 15,000 APIGen calls lift every call category by a wide margin, but the
model now calls on most requests no listed tool serves (irrelevance 0.7625 → 0.204). This is the second outcome
registered in §4: the next step balances APIGen with no-call rows.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 16 (scriptVersionId 389051828), free GPU (T4 x2, one
  used), 2026-12-27/28, after about 2.5 h in the free queue. Wall time 10,455 s (2.90 GPU-hours; estimate 3.0).
- Code: `exp028/apigen-data` at `4e24f7809b3676670accd25d1b77527eba48a888`. Tests: 66 passed. `EXP028 DONE rc= 0`.
- Data: APIGen 22,641 single-call rows survived the fit and leakage filters out of 30,000 candidates; 15,000 used
  (`APIGen train rows 15000`). Weights `exp028_handoff.pt` in the version's output (not uploaded anywhere).

## Gates: EXP-028 vs EXP-026 (same decoding, EXP-023 weights)
| Gate | Rule | EXP-028 | EXP-026 |
|---|---|---|---|
| G0 | integrity | ✓ | ✓ |
| G1 | BFCL simple_python ≥ 0.35 | ✓ **0.3975** (159/400; free decoding 0.3525) | 0.345 |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.204** (calls 0.796; hand-off 0.171) | 0.7625 |
| G3 | multiple fit ≥ 0.90, acc ≥ 0.25 | ✗ fit 0.83; acc **0.355** ✓ (free 0.307) | 0.277 |
| G4 | pooled precision ≥ 0.75 | ✗ 0.289 (218/754) | 0.325 (184/567) |
| G5 | held-out exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.814** (glaive 0.861, ToolACE 0.338); no-call 0.880 ✓; hand-off 0.962 ✓; false hand-off 0.011 ✓ | 0.804 (0.860, 0.243) |
| G6 | chat rep ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep 0.070; BPB 1.1468 (+0.041) | 0.070; 1.1337 |

Distractor exact 0.910 (EXP-026 0.687); 5–7 tools 0.917.

## Error types (EXP-028)
| Category | ok | wrong_values | missing_args | extra_args | wrong_name | unclosed | no_call | handoff |
|---|---|---|---|---|---|---|---|---|
| BFCL simple_python (400) | 159 | 205 | 17 | 0 | 0 | 18 | 0 | 1 |
| BFCL multiple (166) | 59 | 72 | 4 | 0 | 26 | 3 | 0 | 2 |
| held-out ToolACE (74) | 25 | 19 | 6 | 4 | 4 | 14 | 2 | 0 |
| BFCL irrelevance (240) | 49 not a call, 191 called |

## What this means
- **Data was the lever**: APIGen's verified calls lift simple_python +0.053, multiple +0.078, ToolACE exact +0.095,
  distractors +0.223, and `wrong_name` falls (multiple 37 → 26, distractors 21 → 14).
- **The cost is over-calling**: every APIGen row is a call, so on BFCL irrelevance (a request plus one unrelated
  tool) the model now calls 80% of the time. The in-distribution hand-off and no-call tests hold (0.962, 0.880),
  so the model learned "a single listed tool is usually right", not "always call".
- `wrong_values` rises in count (174 → 205) only because 61 former no-call/hand-off/unparsed misses are now calls;
  as a share of calls made it falls.
- Chat and text stay within limits (BPB +0.041 of the 0.05 allowance: the margin is shrinking).
- Next: EXP-029 keeps the APIGen rows and adds 5,000 hand-off examples made from them (the called tool removed;
  answer `<handoff/>`), the same contrast EXP-023 built from glaive and ToolACE.
