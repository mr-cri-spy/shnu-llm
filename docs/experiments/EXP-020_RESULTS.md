# EXP-020 results: repetition-focused DPO on a copy of SHNU GPT

**Verdict: FAIL (G3, G5).** Plain-greedy repetition roughly halved but stayed above the limit, and
tool calls got worse (false calls 5% → 17%). SHNU GPT with routed decoding (EXP-018 R1) stays the default.

Run: Kaggle notebook `kirancrispy/shnu-gpt-decoding` version 5, 2× T4, 6159.5 s, commit
`383e9c388faaf9f4ed6f54e147dafaf256b3ae9e`. Tests first: 40 passed. SFT checkpoint sha256 unchanged.
Output: `exp020/exp020_dpo.pt` (version tag exp020-dpo) in that version's output.

## Data
- On-policy repetition pairs: 3500 chat prompts tried, 1918 pairs (55%).
- UltraFeedback: 1000 train pairs (same first 1000 as EXP-019), 300 held-out.
- On-policy tool pairs: 300 tried, 18 pairs.
- Total 2936 pairs, 734 steps (2 epochs, lr 1e-5). Pair generation 4037.4 s, training 419.3 s.

## Gates
| Gate | Rule | Result | Pass |
|---|---|---|---|
| G0 | integrity, ≥ 2000 pairs | finite, sha unchanged, val reproduced, 2936 pairs | yes |
| G1 | held-out preference accuracy ≥ 0.55 | 0.5867 (mean margin 3.154) | yes |
| G2 | BPB ≤ SFT + 0.05 | 1.11545 vs 1.106216 (+0.009) | yes |
| G3 | plain harness rep and chat rep ≤ 0.10593 | harness 0.1752, chat 0.1351 | **no** |
| G4 | plain EOS-banned content_word_rep ≤ 0.5977 | 0.2877 | yes |
| G5 | plain valid call ≥ 0.9, false call ≤ 0.1 | 0.925 / **0.17** | **no** |

Train accuracy 0.815 (first 50 steps) → 0.995 (last 50): the model fits its training pairs almost perfectly.

## Comparison
| | Harness rep | Content-word rep | Chat rep | Valid call | Exact call | False call |
|---|---|---|---|---|---|---|
| SHNU GPT plain | 0.2814 | 0.4792 | 0.2559 | 0.965 | 0.875 | 0.05 |
| EXP-019 plain | 0.2699 | 0.4497 | 0.2368 | 0.965 | 0.875 | 0.04 |
| EXP-020 plain | 0.1752 | 0.2877 | 0.1351 | 0.925 | 0.795 | 0.17 |
| SHNU GPT routed 1.2 (EXP-018 R1, default) | 0.0209 | 0.1428 | 0.0803 | 0.965 | 0.875 | 0.05 |
| EXP-020 routed 1.2 | 0.0481 | 0.1553 | 0.0498 | 0.925 | 0.795 | 0.17 |

## Reading
- Aiming the pairs at repetition worked in the direction intended: plain repetition fell by about 40–50%. A stronger push would likely cross the line.
- The cost landed on tools. Almost no pairs protected tool behaviour (18 of 2936), and at lr 1e-5 for 2 epochs the model drifted: it now calls tools in 17% of replies that should be plain text.
- Training on repetition and keeping tool calls are in tension for a 125M model. Decoding-time routing (EXP-018) gets both today at zero training cost.

## Decision
Stop the DPO line for now. SHNU GPT + routed decoding (penalty 1.2) is the release candidate. If training-level
repetition is revisited, the next recipe should add no-call protection pairs (plain reply chosen, spurious call
rejected) and a lower learning rate, and should batch on-policy generation (the 3500-prompt generation took 67 minutes of GPU).
