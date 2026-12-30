# EXP-033 — EXP-032 with 48,000 training conversations: results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✗, G3 ✓, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-033.md` / `configs/exp033.json`.
Twice the sample moved the decision on glaive the right way: held-out exact 0.775 → 0.822, glaive call cases
answered in words 112 → 75, glaive no-call cases called 93 → 86, and precision 0.735 → 0.747 (gate 0.75). It did
not move irrelevance: 0.696 → 0.688 (gate 0.75), with 75 of 240 BFCL irrelevance cases called.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 22 (scriptVersionId 390196973), free T4, 2026-12-29/30. Wall time
  about 11,770 s: training 10,935 s (1,500 steps, about 7.3 s a step), eval about 390 s. Code `exp033/qwen-lora-48k`
  at `37fe99089e48ee3bb80705343a6844a7eac25b8b`; 89 tests passed; `EXP033 DONE rc= 0`.
- Train: 48,000 conversations, none dropped (glaive 14,680, APIGen 11,101, dolly 10,658, ToolACE 3,189, glaive
  hand-off 3,093, oasst1 2,503, APIGen hand-off 1,883, ToolACE hand-off 605, ToolACE distractor 223, glaive
  distractor 65). LoRA on 168 layers, 8.8M trainable parameters. Loss 0.86 at step 50, 0.84 at step 1,500 (noisy,
  0.81 to 0.97 between). Adapter: `adapter/exp033_lora.pt` in the version 22 output.

## Gates: EXP-033 vs EXP-032
| Gate | Rule | EXP-033 | EXP-032 |
|---|---|---|---|
| G1 | simple_python ≥ 0.35 | ✓ **0.8475** | 0.8425 |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.688** (hand-off 0.667; 75 of 240 called) | 0.696 |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✓ fit 1.0, acc **0.82** | 0.78 |
| G4 | precision ≥ 0.75 | ✗ **0.747** (503/673) | 0.735 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.822** (glaive 0.846, ToolACE 0.579); no-call **0.891** ✓; hand-off **0.99** ✓; false hand-off 0.0036 ✓ | exact 0.775 |
| G6 | chat repetition ≤ 0.10593 | ✓ 0.038 | 0.038 |

Distractor exact 0.907. Errors: glaive_call no_call 75, wrong_values 23; glaive_no_call called 86; ToolACE call
wrong_values 20; simple_python wrong_values 43, missing_args 15; irrelevance called 75.

## What this means
- More of the same data helps the in-distribution decision (G5) but not BFCL irrelevance (G2). 75 of the 170 wrong
  calls behind G4 are irrelevance cases, so G2 and G4 share one cause.
- Our hand-off rows remove the called tool. When no tool is left, 1 to 3 random pool tools fill the list, which
  makes most hand-offs easy: the listed tools have nothing to do with the request. BFCL's irrelevance cases list
  one tool on a nearby topic that still cannot serve the request. The training data has few rows like that.
- Next: EXP-034 changes one variable, the fill of those hand-offs: one tool on a nearby topic (shares at least two
  words with the request or the removed tool, no name word with the removed tool) instead of random tools. Train
  only; the val hand-offs keep the random fill, so G5 stays comparable. Sample size and everything else stay EXP-033's.

## Repeat run (version 23, scriptVersionId 390262657, same commit and config)
Version 23 ran EXP-033 again by mistake (the notebook cell had not been changed). Same code, data and seed; only GPU
non-determinism differs. Wall time about 10,790 s. simple 0.8575, multiple 0.815, irrelevance 0.696 (73 called),
precision **0.754** (506/671, G4 passes), held-out exact 0.814; verdict G2 and G5 fail. So run-to-run noise is
about ±0.01 on these gates: G4 sits on its line, G2 (0.69 to 0.70) and G5 (0.81 to 0.82) are clearly short.
