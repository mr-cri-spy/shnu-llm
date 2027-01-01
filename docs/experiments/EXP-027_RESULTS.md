# EXP-027 — Tool names by mean: results

**Verdict: FAIL** (G0 ✓, G1 ✗, G2 ✓, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-027.md` / `configs/exp027.json`
(unchanged). Mean scoring of the tool name makes `wrong_name` worse on every list category; by the registered
rule (§4) it is dropped and EXP-026's decoding stays. The prefix cache is kept: same answers, 2.3x faster.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 15 (scriptVersionId 388952549), free GPU (T4 x2, one
  used), 2026-12-27, after about 2 h 40 min in the free queue. Wall time 5,025 s (1.40 GPU-hours; EXP-026 3.28 h;
  estimate 1.5).
- Code: `exp027/name-mean` at `58b3590b0bb52d958d250a641b56f4e3501cdeed`. Tests: 60 passed. `EXP027 DONE rc= 0`.
- Weights: EXP-023's `exp023_handoff.pt`, read only; G0 sha check passed. No training.

## Gates: mean names (EXP-027) vs EXP-026
| Gate | Rule | EXP-027 | EXP-026 |
|---|---|---|---|
| G1 | BFCL simple_python ≥ 0.35 | ✗ 0.345 (138/400) | 0.345 |
| G2 | irrelevance not a call ≥ 0.75 | ✓ 0.7625 | 0.7625 |
| G3 | multiple fit ≥ 0.90, acc ≥ 0.25 | ✗ fit 0.83; acc 0.271 | 0.277 |
| G4 | pooled precision ≥ 0.75 | ✗ 0.323 (183/567) | 0.325 |
| G5 | held-out exact ≥ 0.85 (…) | ✗ 0.803 (glaive 0.860, ToolACE 0.230); no-call 0.883; hand-off 0.969; false hand-off 0.0097 | 0.804 (0.860, 0.243) |
| G6 | chat rep ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ 0.070; 1.1337 | same |

Distractor exact 0.672 (EXP-026 0.687).

## wrong_name (the targeted error)
| Category | EXP-027 | EXP-026 |
|---|---|---|
| BFCL multiple | 39 | 37 |
| held-out distract | 24 | 21 |
| held-out ToolACE | 12 | 11 |

## What this means
- Mean log-probability over a name's tokens favours names whose few tokens are each likely; it does not fix the
  model's choice of tool and makes it slightly worse. Dropped; summed scoring stays.
- Categories with one listed tool (simple_python, glaive call) are identical to EXP-026, case for case in counts:
  on the GPU the prefix cache reproduced EXP-026's guided decoding while taking 1.40 h instead of 3.28 h.
- Decoding-only changes are close to exhausted on EXP-023's weights: what remains is `wrong_values` (173 of 262
  simple_python misses) and tool choice, which need the model to know more, i.e. training data.
- Next: EXP-028, a short fine-tune that adds an Apache-2.0 function-calling set with grounded argument values,
  evaluated with EXP-026's decoding and the prefix cache.
