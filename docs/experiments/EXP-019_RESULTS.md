# EXP-019 results: DPO preference tuning of a copy of SHNU GPT

**Verdict: FAIL (G3).** DPO gave a small preference gain and kept tool calls and language ability,
but plain-greedy repetition stayed above the limit.

Run: Kaggle notebook `kirancrispy/shnu-gpt-decoding` version 4, 2× T4, 3610.3 s, commit
`10cc12b0d723f7bfc28fc3b0e2569a154236ef6f`. Tests first: 37 passed. SFT checkpoint sha256 unchanged.
Output: `exp019/exp019_dpo.pt` (version tag exp019-dpo) in that version's output; SHNU GPT and the frozen base untouched.

## Data
- UltraFeedback binarized (MIT, revision 3949bf5f): 6000 train pairs kept of 61,135 rows (1892 unusable, 7822 too long); 300 held-out of 2000 test rows.
- On-policy anti-repetition: 1000 chat prompts tried, 540 pairs (54% of SHNU GPT's greedy replies repeat ≥ 0.2).
- On-policy tool pairs: 300 tried, 18 pairs (SHNU GPT's call differed from gold in 6%).
- Total 6558 pairs, 820 steps. Pair generation 1341.8 s, training 515.0 s.

## Gates
| Gate | Rule | Result | Pass |
|---|---|---|---|
| G0 | integrity, ≥ 2000 pairs | losses finite, sha unchanged, val 2283 / 834,357, 6558 pairs | yes |
| G1 | held-out preference accuracy ≥ 0.6 | 0.600 (mean margin 1.668) | yes, at the line |
| G2 | BPB ≤ SFT + 0.05 | 1.105777 vs SFT 1.106216 | yes |
| G3 | plain greedy harness rep and chat rep ≤ 0.10593 | harness 0.2699, chat 0.2368 | **no** |
| G4 | plain EOS-banned content_word_rep ≤ 0.5977 | 0.4497 | yes |
| G5 | plain valid call ≥ 0.9, false call ≤ 0.1 | 0.965 / 0.04 | yes |

Train accuracy rose from 0.548 (first 50 steps) to 0.618 (last 50).

## Plain vs routed decoding (penalty 1.2)
| | Harness rep | Content-word rep | Chat rep | Stop rate | Valid call | Exact call | False call |
|---|---|---|---|---|---|---|---|
| SHNU GPT plain (EXP-016) | 0.2814 | 0.4792 | 0.2559 | 0.445 | 0.965 | 0.875 | 0.05 |
| EXP-019 plain | 0.2699 | 0.4497 | 0.2368 | 0.415 | 0.965 | 0.875 | 0.04 |
| SHNU GPT routed (EXP-018 R1) | 0.0209 | 0.1428 | 0.0803 | 0.58 | 0.965 | 0.875 | 0.05 |
| EXP-019 routed | 0.0689 | 0.1723 | 0.0525 | 0.545 | 0.965 | 0.875 | 0.04 |

## Reading
- At lr 2e-6 for one epoch the weights barely moved (BPB unchanged to 4 decimals). The change was too small to fix repetition.
- Only 540 of 6558 pairs (8%) targeted repetition; the UltraFeedback pairs dominate and teach general preference, not "don't loop".
- With routed decoding EXP-019 repeats less in held-out chat (0.053 vs 0.080) but more on the fixed harness prompts (0.069 vs 0.021). That is mixed, not a clear win, so SHNU GPT + routed decoding (EXP-018 R1) stays the serving default.

## Next
EXP-020: a repetition-focused DPO pass. Most pairs are on-policy repetitive replies vs gold, a higher learning rate, and the same gates.
