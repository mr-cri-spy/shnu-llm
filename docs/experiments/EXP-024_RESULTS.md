# EXP-024 — Handoff, two epochs: results

**Verdict: FAIL** (G0 ✓, G1 ✗, G2 ✓, G3 ✗, G4 ✗, G5 ✗, G6 ✗). Registration: `EXP-024.md` / `configs/exp024.json`
(unchanged). The 512-token SHNU GPT (`exp016_sft.pt` + EXP-018 routed decoding) stays the default.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 10, free GPU (T4 x2, one used), started 2026-12-24
  ~19:45 UTC, finished ~23:14 UTC. Result read 2026-12-26.
- Code: `exp024/handoff-2ep` at `47ba0155e119fee6de236eb28978a6bb832a5e7d`. Tests: 41 passed. `EXP024 DONE rc= 0`.
- Wall time 12,550.6 s (3.49 GPU-hours; estimate 3.4).
- Data build identical to EXP-023 (same stats: ToolACE 6,413 converted, first_unparsed 0.0089; 394 distractors;
  train 47,523 conversations, 21.9 M tokens; 0 leaking rows).
- Output `exp024_handoff.pt` in the notebook output; `exp016_sft.pt` only read.

## Gates
| Gate | Rule | EXP-024 | EXP-023 (1 epoch) |
|---|---|---|---|
| G0 | integrity, data check | ✓ | ✓ |
| G1 | BFCL simple_python ≥ 0.35 | ✗ **0.2425** (400) | 0.2525 |
| G2 | BFCL irrelevance not a call ≥ 0.75 | ✓ **0.85** (hand-off 0.483 of replies) | 0.7625 |
| G3 | BFCL multiple: fit ≥ 0.90 and acc ≥ 0.25 | ✗ fit 0.83 (166/200), acc **0.187** | 0.83 / 0.181 |
| G4 | BFCL pooled precision ≥ 0.75 | ✗ **0.263** (128/486 calls) | 0.231 |
| G5 | held-out exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.798** (glaive 0.857, ToolACE **0.203**); no-call 0.896 ✓; hand-off 0.980 ✓; false hand-off 0.012 ✓ | 0.796 (0.852 / 0.230) |
| G6 | chat repetition ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✗ rep 0.059 ✓; **BPB 1.1637 vs 1.1062 (+0.058)** | ✓ (+0.027) |

Reported: distractor exact 0.619 (2–4 tools 0.609, 5–7 tools 0.667); chat stop rate 0.465. Baseline (exp016, 512):
simple_python 0.183, irrelevance 0.449, precision 0.149 (unchanged from EXP-021/023).

## Error types (reported, not gated)
| Category | ok | wrong_values | missing_args | extra_args | wrong_name | unclosed | unparsed | no_call | handoff |
|---|---|---|---|---|---|---|---|---|---|
| BFCL simple_python (400) | 97 | 123 | 47 | 1 | 2 | 23 | 17 | 77 | 13 |
| BFCL multiple (166) | 31 | 45 | 16 | 0 | 34 | 7 | 7 | 21 | 5 |
| held-out glaive_call (748) | 641 | 21 | 13 | 11 | 0 | 13 | 2 | 39 | 8 |
| held-out ToolACE (74) | 15 | 19 | 5 | 1 | 12 | 18 | 1 | 1 | 2 |
| held-out distract (134) | 83 | 1 | 14 | 2 | 22 | 2 | 1 | 2 | 7 |

Not-a-call categories: BFCL irrelevance 36 calls of 240; glaive no-call 82 of 792; hand-off 8 of 391.

## What this means (per §4 of the registration)
- **A second pass does not raise call accuracy** (simple_python 0.25 → 0.24, ToolACE 0.23 → 0.20). Data seen once
  was not the limit.
- **It costs general text:** BPB +0.058 fails G6. Two epochs are ruled out for this mix.
- It made the model more careful: irrelevance 0.76 → 0.85, precision 0.23 → 0.26.
- **The error types choose the next step.** Misses that break the tool's own schema (wrong name, missing or extra
  arguments, unclosed or unparsed calls) are 90 of 303 simple_python misses, 64 of 135 multiple misses, 37 of 59
  ToolACE misses and 41 of 51 distractor misses. Those can be removed at decoding time, without training, by
  decoding calls against the listed schemas: the name is chosen from the listed tools, keys from the tool's
  parameters (required ones before the call may close), and values by type. That is EXP-025.
- `wrong_values` (argument grounding) is the largest single type on BFCL and is not addressed by EXP-025.
- In every case the 512-token SHNU GPT stays the default.
