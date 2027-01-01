# EXP-026 — Copied values: results

**Verdict: FAIL** (G0 ✓, G1 ✗, G2 ✓, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-026.md` / `configs/exp026.json`
(unchanged). Copying string values from the request is a small, clean gain over EXP-025 on every call category
and costs nothing elsewhere; by the registered rule (§4) it becomes the `/chat` default. simple_python ends 0.005
short of G1.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 14 (scriptVersionId 388832426), free GPU (T4 x2, one
  used), 2026-12-27. Wall time 11,793 s (3.28 GPU-hours; estimate 2.0: scoring up to 400 copy candidates per string
  value re-ran the whole prompt for every batch).
- Code: `exp026/copy-values` at `2b8125866f3422031d8d3a605e2747e4ccadce33`. Tests: 54 passed. `EXP026 DONE rc= 0`.
- Weights: EXP-023's `exp023_handoff.pt` (private dataset `kirancrispy/shnu-exp023-handoff`), read only; G0 sha
  check passed. No training; the retrain fallback did not run.
- The same version first served `main` (bbb5eee) from HF revision cb3b54c and posted a tool request and a chat
  request to `/chat`: `MAIN SERVE OK`.

## Gates: copied values (EXP-026) vs guided (EXP-025) vs free decoding, same weights
| Gate | Rule | EXP-026 | EXP-025 | Free |
|---|---|---|---|---|
| G0 | integrity | ✓ | ✓ | — |
| G1 | BFCL simple_python ≥ 0.35 | ✗ **0.345** (138/400) | 0.335 | 0.2525 |
| G2 | BFCL irrelevance not a call ≥ 0.75 | ✓ 0.7625 | 0.7625 | 0.7625 |
| G3 | multiple: fit ≥ 0.90 and acc ≥ 0.25 | ✗ fit 0.83; acc **0.277** ✓ | 0.259 | 0.181 |
| G4 | BFCL pooled precision ≥ 0.75 | ✗ **0.325** (184/567) | 0.312 | 0.231 |
| G5 | held-out exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.804** (glaive 0.860, ToolACE 0.243); no-call 0.883 ✓; hand-off 0.969 ✓; false hand-off 0.0097 ✓ | 0.803 (0.860, 0.230) | 0.797 (0.852, 0.230) |
| G6 | chat repetition ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep 0.070; BPB 1.1337 (+0.027) | same | same |

Distractor exact: 0.687 (EXP-025 0.687; free 0.552); 2–4 tools 0.682, 5–7 tools 0.708.

## Error types (EXP-026)
| Category | ok | wrong_values | missing_args | extra_args | wrong_name | unclosed | no_call | handoff |
|---|---|---|---|---|---|---|---|---|
| BFCL simple_python (400) | 138 (+4) | 173 (−1) | 33 | 0 | 0 | 16 (−3) | 30 | 10 |
| BFCL multiple (166) | 46 (+3) | 51 (−3) | 10 | 0 | 37 | 6 | 7 | 9 |
| held-out ToolACE (74) | 18 (+1) | 20 | 6 | 4 | 11 | 14 (−2) | 1 | 0 |
| held-out distract (134) | 92 | 2 | 10 | 1 | 21 | 0 | 1 | 7 |

(± vs EXP-025.)

## What this means
- **Copying helps a little, everywhere it can, and hurts nowhere**: simple_python +0.010, multiple +0.018, precision
  +0.013, ToolACE exact +0.013, glaive and distractors unchanged. Both conditions of §4's "helps" outcome hold
  (simple_python and held-out exact above EXP-025), so `guided_copy` becomes the `/chat` default.
- `unclosed` drops (simple 19 → 16, ToolACE 16 → 14): a copied span can close a value that free decoding ran past
  the budget with.
- `wrong_values` barely moves (174 → 173): most wrong values are not words of the request (numbers, normalised
  forms), or the model prefers the wrong span. Copying is not the lever for the bulk of them.
- `wrong_name` is now the largest fixable error outside values: 37 of 120 multiple misses, 21 of 42 distractor
  misses, 11 of 56 ToolACE misses. Next: EXP-027 scores the tool name by mean, not summed, log-probability, so long
  names are not penalised for their length.
- Speed: 3.28 h is too slow for the serve path and for the next runs. A prefix-cached scorer (same scores, tested)
  runs the prompt once per choice; EXP-027 uses it.
