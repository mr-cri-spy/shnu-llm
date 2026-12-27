# EXP-025 — Guided calls: results

**Verdict: FAIL** (G0 ✓, G1 ✗, G2 ✓, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-025.md` / `configs/exp025.json`
(unchanged). Guided decoding is a clear gain on the same weights and is already the `/chat` default (PR 24); the
1024-token model still does not replace the 512-token SHNU GPT.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 11 (scriptVersionId 388647640), free GPU (T4 x2, one
  used), 2026-12-26/27. Wall time ~4,292 s (1.19 GPU-hours; estimate 2.0).
- Code: `exp025/guided-calls` at `928488e80795bbca26fc6cbaca23753508b6c3b3`. Tests: 49 passed. `EXP025 DONE rc= 0`.
- Weights: EXP-023's `exp023_handoff.pt`, attached as the private dataset `kirancrispy/shnu-exp023-handoff` (made
  from version 9's output); read only (G0 sha check passed). No training; the retrain fallback did not run.

## Gates (guided) and the same replies decoded freely
| Gate | Rule | Guided (EXP-025) | Free, same weights |
|---|---|---|---|
| G0 | integrity | ✓ | — |
| G1 | BFCL simple_python ≥ 0.35 | ✗ **0.335** (400) | 0.2525 |
| G2 | BFCL irrelevance not a call ≥ 0.75 | ✓ 0.7625 | 0.7625 |
| G3 | multiple: fit ≥ 0.90 and acc ≥ 0.25 | ✗ fit 0.83; acc **0.259** ✓ | 0.181 |
| G4 | BFCL pooled precision ≥ 0.75 | ✗ **0.312** (177/567) | 0.231 |
| G5 | held-out exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.803** (glaive 0.860, ToolACE 0.230); no-call 0.883 ✓; hand-off 0.969 ✓; false hand-off 0.0097 ✓ | exact ~0.797 (glaive 0.852, ToolACE 0.230) |
| G6 | chat repetition ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep 0.070; BPB 1.1337 (+0.027) | same (not a call) |

Distractor exact: guided 0.687 (free 0.552).

## Error types (guided)
| Category | ok | wrong_values | missing_args | extra_args | wrong_name | unclosed | no_call | handoff |
|---|---|---|---|---|---|---|---|---|
| BFCL simple_python (400) | 134 | 174 | 33 | 0 | 0 | 19 | 30 | 10 |
| BFCL multiple (166) | 43 | 54 | 10 | 0 | 37 | 6 | 7 | 9 |
| held-out ToolACE (74) | 17 | 20 | 5 | 4 | 11 | 16 | 1 | 0 |

## What this means
- **Guided decoding helps on every call category and costs nothing elsewhere**: simple_python +0.083, multiple
  +0.078 (now above G3's accuracy bar), precision +0.081, distractors +0.135, glaive exact +0.008. Not-a-call
  categories and chat are unchanged by construction.
- **No more invalid JSON or unknown keys.** What is left is meaning, not format: `wrong_values` (argument grounding)
  is now 65% of simple_python misses, and `wrong_name` (tool choice) dominates the rest of multiple.
- `unclosed` remains where long values (e.g. ToolACE strings) run past the 96-token budget.
- ToolACE exact did not move (0.230): its misses are values and names, not format.
- Next: argument grounding. Candidates, cheapest first: (1) copy-biased value decoding (prefer spans from the user
  turn for string values); (2) more ToolACE-style training with values copied from the request. G4's 0.75 bar is
  likely out of reach for a 125M model; the registered bar stays.
