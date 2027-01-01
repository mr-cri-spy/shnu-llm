# EXP-036 results: PASS (all 7 gates)

Kaggle notebook kirancrispy/shnu-gpt-decoding version 26 (run 390981266), GPU T4, 14,134 s, started 2026-12-31
12:35 UTC on the last 1 h 8 min of the weekly free quota (Kaggle let the run finish past it). Commit df4da08.
Train: 64,077 conversations (979 glaive chats ending on a promise dropped), 2,003 steps, final loss about 0.80.

| Gate | Threshold | EXP-036 | EXP-035 |
|---|---|---|---|
| G1 BFCL simple_python | >= 0.35 | 0.855 | 0.8625 |
| G2 BFCL irrelevance | >= 0.75 | 0.817 | 0.771 |
| G3 multiple fit / acc | >= 0.90 / >= 0.25 | 1.00 / 0.80 | 1.00 / 0.81 |
| G4 call precision | >= 0.75 | 0.781 | 0.774 |
| G5 held-out exact | >= 0.85 | **0.886** | 0.771 |
| G5 glaive no-call (without promise-only cases) | >= 0.88 | 0.986 | 0.981 |
| G5 hand-off | >= 0.85 | 0.990 | 0.9875 |
| G5 false hand-off | <= 0.05 | 0.028 | 0.019 |
| G6 chat repetition | <= 0.10593 | 0.041 | 0.033 |

Reported, not gated: glaive no-call on the EXP-035 definition (promise-only cases included) 0.807; the
154 promise-only cases: 144 now answered with a call. glaive_call 0.912 (no_call misses 101 -> 1), toolace_call
0.632 (48/76).

Next: the end-to-end chat check (SHNU 125M + this adapter through the /chat router). Its step in version 26 stopped
before running: the BFCL clone folder was already used by the training step (fixed on serve/tool-router 21d46a0).
