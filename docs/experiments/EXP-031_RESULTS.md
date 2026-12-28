# EXP-031 — Open-model baseline (Qwen2.5-0.5B-Instruct, no training): results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✗, G3 ✓, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-031.md` / `configs/exp031.json`
(unchanged). As published, the open model makes calls far better than SHNU 125M (simple_python 0.80 vs 0.39,
held-out exact 0.88 vs 0.74) but almost never declines one: it calls on 96% of irrelevant BFCL requests, 67% of
glaive no-call turns and 95% of hand-off cases, and never uses `<handoff/>`. That is exactly what EXP-032's
training data (hand-off rows, no-call turns) teaches, so EXP-032 runs as registered.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 19 (scriptVersionId 389439027), free T4, 2026-12-28, after about
  2 hours in Kaggle's queue. Wall time 783 s (eval 326 s for 2,167 held-out cases). Code
  `exp031/open-model-baseline` at `f4b7060bcd11f77df6d3a08225e137ce56d5c414`; `EXP031 DONE rc= 0`.
- Model `Qwen/Qwen2.5-0.5B-Instruct` at Hub revision `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0).

## Gates: EXP-031 vs EXP-030 (SHNU 125M, best SHNU run per gate in brackets)
| Gate | Rule | EXP-031 (Qwen, no training) | EXP-030 (SHNU) |
|---|---|---|---|
| G0 | files, revision, cases scored | ✓ | ✓ |
| G1 | simple_python ≥ 0.35 | ✓ **0.8025** | 0.3925 (0.4075) |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.042** (230 of 240 called) | 0.542 (0.7625) |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✓ fit 1.0, acc **0.765** | fit 0.83, acc 0.361 |
| G4 | precision ≥ 0.75 | ✗ 0.571 (474/830) | 0.323 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.881** ✓ (glaive 0.918, ToolACE 0.513); no-call **0.335** ✗; hand-off **0.055** ✗; false hand-off 0.0 ✓ | exact 0.742; no-call 0.923; hand-off 0.949 |
| G6 | chat repetition ≤ 0.10593 | ✓ 0.032 | 0.075 |

Distractor exact 0.854 (2-4 tools 0.841, 5-7 tools 0.895). BFCL misses: simple_python wrong_values 57,
missing_args 21; multiple wrong_values 27, missing_args 13, wrong_name 4.

## What this means
- Calling is solved at 0.5B: G1, G3 and held-out exact pass with no training, and the call misses left are mostly
  wrong values, not wrong tools.
- Declining is the gap: G2, G5 no-call and G5 hand-off fail because the model calls whenever tools are listed.
  The system prompt alone does not teach `<handoff/>` (0 uses).
- G4 is bounded by both: even with no irrelevance calls, 474 correct of 600 simple + multiple calls is 0.79, so
  EXP-032 must cut irrelevance calls to about 30 or fewer and keep call accuracy to pass G4.
- Next: EXP-032 (registered, queued as version 20) trains a LoRA adapter on the EXP-030 mix, which holds the
  hand-off and no-call examples this model lacks.
