# EXP-030 — APIGen hand-off at half (2,500 rows): results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✗, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-030.md` / `configs/exp030.json`
(unchanged). Halving the APIGen hand-off rows lands between EXP-028 and EXP-029 on every axis that moved:
irrelevance 0.542 (EXP-029 0.617, EXP-028 0.204) and held-out exact 0.742 (EXP-029 0.715, EXP-028 0.814).
No point of the share sweep passes G2 and G5 together, so the hand-off share is exhausted as a lever.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 18 (scriptVersionId 389312136), free T4 x2, 2026-12-28. Wall time
  10,966 s (3.05 GPU-hours). Code `exp030/apigen-handoff-half` at `908699d2e5d01a2f03cd4a3777b9968c0b49c391`;
  `EXP030 DONE rc= 0`. Weekly Kaggle GPU quota after the run: 14:41 of 30 h.

## Gates: EXP-030 vs EXP-029 vs EXP-028 (hand-off rows 2,500 / 5,000 / 0)
| Gate | Rule | EXP-030 | EXP-029 | EXP-028 |
|---|---|---|---|---|
| G1 | simple_python ≥ 0.35 | ✓ **0.3925** | 0.4075 | 0.3975 |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.542** (hand-off 0.513) | 0.617 | 0.204 |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✗ fit 0.83 (34 of 200 over 1,024 tokens); acc 0.361 | 0.349 | 0.355 |
| G4 | precision ≥ 0.75 | ✗ 0.323 (217/671) | 0.340 | 0.289 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.742** (glaive 0.782, ToolACE 0.338); no-call 0.923 ✓; hand-off 0.949 ✓; false hand-off 0.0097 ✓ | 0.715 | 0.814 |
| G6 | rep ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep 0.075; BPB 1.1479 (+0.042) | +0.045 | +0.041 |

Distractor exact 0.761 (EXP-029 0.739, EXP-028 0.910). Errors: simple_python wrong_values 194 of 400, missing_args 33;
glaive_call no_call 93 (EXP-029 115, EXP-028 34).

## What this means
- The three runs trace one trade-off curve: each hand-off row that teaches "don't call" on irrelevance also costs
  real calls on held-out glaive. The best held-out exact on that curve (0.814, no hand-off rows) is still under 0.85,
  and the best irrelevance with APIGen (0.617) is under 0.75. No share passes both.
- G4 (0.32 vs 0.75) and G3 fit (0.83 vs 0.9, a context-length limit) have not moved across EXP-022 to EXP-030.
  Most BFCL misses are wrong argument values, not the call decision.
- Conclusion: at 125M parameters with this data, more data-mix runs on free Kaggle are unlikely to pass G2 to G5.
  The next step is a strategy choice (scope of the launch bar, or a larger or open base model for tool calls),
  not another share sweep.
