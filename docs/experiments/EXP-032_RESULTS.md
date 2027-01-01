# EXP-032 — Qwen2.5-0.5B-Instruct + LoRA on the EXP-030 mix: results

**Verdict: FAIL** (G0 ✓, G1 ✓, G2 ✗, G3 ✓, G4 ✗, G5 ✗, G6 ✓), but the closest run yet. Registration: `EXP-032.md`
/ `configs/exp032.json` (with the own-LoRA and batch 4 × 8 changes made before this run). The fine-tune taught
the open model to decline: irrelevance 0.042 → 0.696 (gate 0.75), hand-off 0.055 → 0.985, glaive no-call 0.335 →
0.883, precision 0.571 → 0.735 (gate 0.75), while simple and multiple calls rose (0.80 → 0.84, 0.765 → 0.78). What
it cost: 112 of 748 held-out glaive call cases now get a plain reply, so held-out exact falls 0.881 → 0.775.

## Run
- Kaggle `kirancrispy/shnu-gpt-decoding` version 21 (scriptVersionId 389513446), free T4, 2026-12-28. Wall time
  5,665 s: training 4,929 s (750 steps), eval about 430 s. Code `exp032/qwen-lora` at
  `f1e316f1ac1d2793b234000f8f6c91b720729642`; 86 tests passed; `EXP032 DONE rc= 0`. Version 20 had stopped at the
  tests (peft vs Kaggle's torchao), with no GPU time spent.
- Train: 24,000 conversations, none dropped (glaive 7,390, dolly 5,316, APIGen 5,657, ToolACE 1,572, oasst1 1,201,
  hand-off 2,734, distractor 130). LoRA on 168 layers, 8.8M trainable parameters. Loss 0.91 at step 50, 0.84 at
  step 750. Adapter: `adapter/exp032_lora.pt` in the version 21 output.

## Gates: EXP-032 vs EXP-031 (same model, no training) vs EXP-030 (SHNU 125M)
| Gate | Rule | EXP-032 | EXP-031 | EXP-030 |
|---|---|---|---|---|
| G1 | simple_python ≥ 0.35 | ✓ **0.8425** | 0.8025 | 0.3925 |
| G2 | irrelevance not a call ≥ 0.75 | ✗ **0.696** (hand-off 0.683; 73 of 240 called) | 0.042 | 0.542 |
| G3 | multiple fit ≥ 0.9, acc ≥ 0.25 | ✓ fit 1.0, acc **0.78** | 0.765 | 0.361 |
| G4 | precision ≥ 0.75 | ✗ **0.735** (493/671) | 0.571 | 0.323 |
| G5 | exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.775** (glaive 0.797, ToolACE 0.566); no-call **0.883** ✓; hand-off **0.985** ✓; false hand-off 0.0036 ✓ | exact 0.881; no-call 0.335; hand-off 0.055 | exact 0.742 |
| G6 | chat repetition ≤ 0.10593 | ✓ 0.038 | 0.032 | 0.075 |

Distractor exact 0.907. Errors: glaive_call no_call 112 (EXP-031: 0), glaive_no_call called 93; simple_python
wrong_values 44, missing_args 16.

## What this means
- Four of six content gates pass and two are within 0.02 (G2 0.696 vs 0.75 is the larger gap; G4 0.735 vs 0.75).
- The remaining failure is one decision: call or answer in words on glaive. 112 call cases got words and 93 no-call
  cases got calls, so the model has not learned glaive's line between them from 7,390 glaive conversations.
- Next: EXP-033 changes one variable, the training sample, 24,000 → 48,000 conversations from the same mix
  (about 14,800 glaive), to give the model more of that decision. Everything else stays EXP-032's.
