# EXP-023 — Handoff rerun: results

**Verdict: FAIL** (G0 ✓, G1 ✗, G2 ✓, G3 ✗, G4 ✗, G5 ✗, G6 ✓). Registration: `EXP-023.md` / `configs/exp023.json`
(unchanged). The 512-token SHNU GPT (`exp016_sft.pt` + EXP-018 routed decoding) stays the default.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 9, free GPU (T4 x2, one used), 2026-12-24.
- Code: `exp023/handoff` at `bd35239e012e1594ceed82360b5bf09addb034f6` (kernel fix after version 8, which stopped in
  its own tests before any data build: the config override leaked into the EXP-022 tests).
- Wall time 7,679 s (2.13 GPU-hours). Tests: 38 passed. `EXP023 DONE rc= 0`.
- Output `exp023_handoff.pt` (tag `exp023-handoff`) in the notebook output; `exp016_sft.pt` only read (G0).

## Data (from the build log)
- ToolACE: 11,294 English rows; 6,413 converted; **first_multi 4,010, first_unparsed 100 (0.0089 ≤ 0.05)**;
  no_tools 766. Data check passed.
- After fitting at 1,024 tokens, ToolACE kept 4,443 train / 93 val conversations.
- BFCL leakage filter dropped 8,601 train conversations; 0 leaking rows left.
- Augmentation: 5,000 hand-off examples, but only **394 distractor examples** (registered: 5,000). Hand-off took
  the first 5,000 of 7,721 call-first candidates and 2,327 did not fit, so few were left for distractors. This
  shortfall was not a gate; it is the main deviation from the registered mix.
- Train: 47,523 conversations, 21.9 M tokens.

## Gates
| Gate | Rule | Result | EXP-016 baseline (512) |
|---|---|---|---|
| G0 | integrity, data check | ✓ | — |
| G1 | BFCL simple_python ≥ 0.35 | ✗ **0.2525** (400 cases) | 0.183 |
| G2 | BFCL irrelevance not a call ≥ 0.75 | ✓ **0.7625** (hand-off 0.567 of replies) | 0.449 |
| G3 | BFCL multiple: fit ≥ 0.90 and acc ≥ 0.25 | ✗ fit **0.83** (166/200), acc **0.181** | fit 0.01 |
| G4 | BFCL pooled precision ≥ 0.75 | ✗ **0.231** (131/567 calls) | 0.149 |
| G5 | held-out exact ≥ 0.85; no-call ≥ 0.88; hand-off ≥ 0.85; false hand-off ≤ 0.05 | ✗ exact **0.796** (glaive 0.852, ToolACE **0.230**); no-call 0.883 ✓; hand-off 0.969 ✓; false hand-off 0.0097 ✓ | — |
| G6 | chat repetition ≤ 0.10593; BPB ≤ exp016 + 0.05 | ✓ rep **0.070**; BPB 1.1337 vs 1.1062 (+0.027) | — |

Reported: distractor exact 0.552 (2–4 tools 0.564, 5–7 tools 0.500).

## What this means
- **Hand-off works.** On held-out cases where the needed tool was removed, 96.9% of replies were not a call;
  only 1% of real call cases were wrongly handed off. On BFCL irrelevance, 76% of replies were not a call
  (EXP-016: 45%).
- **Reach on new tools improved but is far from the bar:** simple_python 0.18 → 0.25; multiple now fits
  (1% → 83%) but scores 0.18. Most BFCL calls it makes are wrong (precision 0.23).
- **ToolACE was not learned well:** held-out ToolACE exact 0.23 against glaive 0.85. The pooled exact (0.796)
  missed G5 only because of ToolACE.
- **Chat did not regress:** repetition improved (0.081 → 0.070 with routed decoding), BPB rose 0.027.
- Per the registration (§7 of EXP-022): G5 failed, so this checkpoint does not replace the 512-token default.
- Next: find why ToolACE calls fail (names with spaces, argument types, or formatting) from `exp023_cases.jsonl`
  before any further training; and fix the distractor shortfall (hand-off and distractor quotas drawn
  from separate pools).
