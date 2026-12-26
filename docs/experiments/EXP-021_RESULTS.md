# EXP-021 results: Gatekeeper (confidence-gated tool calls) and first BFCL v4 numbers

**Verdict: FAIL (G1, G2).** SHNU GPT's token confidence nearly reaches the in-distribution bar but
misses it, and it does not transfer to the public benchmark at all.

Run: Kaggle notebook `kirancrispy/shnu-gpt-decoding` version 6, 2× T4, 2129.2 s, commit
`20ef4a240bcd75a9eb524c5ee7618a704c80a983`. Tests first: 19 passed. Val set rebuilt to the EXP-016
numbers (2283 conversations, 834,357 tokens). BFCL files matched their registered sha256. Weights:
`exp016_sft.pt` from notebook `shnu gpt` (read only). Decoding: EXP-018 R1 (routed, penalty 1.2).

## Accuracy with no threshold
| Set | Cases | Accuracy |
|---|---|---|
| glaive call (held-out) | 628 | 0.896 |
| glaive no-call (held-out) | 736 | 0.902 |
| BFCL v4 simple_python | 377 | **0.183** |
| BFCL v4 multiple | 2 | 0.0 (198 of 200 did not fit 512 tokens) |
| BFCL v4 irrelevance | 234 | **0.449** |

BFCL uses a simplified AST checker and SHNU's own prompt format, so these are close to, not equal to,
leaderboard numbers.

## Threshold (picked on the calibration half only)
Score chosen: lowest token probability over the decision span, τ = 0.7033
(calibration: 554 of 669 kept, coverage 0.828, precision 0.951). The mean log-probability score kept
only 46% at the same precision.

## Gates
| Gate | Rule | Result | Pass |
|---|---|---|---|
| G0 | val set, BFCL sha256, checkpoint unchanged | all hold | yes |
| G1 | test half: precision ≥ 0.95 and coverage ≥ 0.60 | precision **0.942**, coverage 0.822 (571 of 695 kept) | **no** |
| G2 | BFCL pooled: ≥ 20 kept and precision ≥ 0.90 | 48 kept (7.8%), precision **0.583** | **no** |

BFCL at τ, by category: simple_python 37 of 377 kept, precision 0.649; irrelevance 11 of 234 kept,
precision 0.364; multiple 0 of 2 kept.

## Reading
- In distribution, confidence is a strong signal: keeping the 82% of requests SHNU is surest of raises
  accuracy from about 0.90 to 0.94. It falls 0.008 short of the registered 0.95.
- On new tools (BFCL) SHNU is mostly wrong (18% on simple calls) and its confidence does not know it:
  among the few cases it is sure of, 42% are still wrong. A token-probability threshold cannot make it a
  safe front door for unfamiliar tools.
- Most BFCL "multiple" cases do not fit the 512-token context with their function lists, so that
  category is untested.

## What this means (per section 7 of the registration)
G1 fails narrowly and G2 fails clearly. Next options, each to be registered separately: a small trained
confidence probe instead of raw token probabilities, and abstention SFT on a mix of tool sets (so SHNU
learns to hand off unfamiliar tools). Until then SHNU GPT should only call tools it was trained on,
with every call validated.
