# EXP-017 results — reply-time repetition controls on SHNU GPT

Run: Kaggle notebook `kirancrispy/shnu-gpt-decoding` version 1 (scriptVersionId 387127472), GPU T4 x2,
commit `efa7ef4fe04af975cb95346ab4ca99c121a7a11f`, 3855.7 s, 2026-12-23 UTC. 10 tests passed first.
Subject: `exp016_sft.pt` from the `shnu gpt` notebook output. Val set rebuilt: n 2283, tokens 834,357 (matches).

| setting | harness rep | EOS-banned content_word_rep | chat rep | chat stop rate | valid call | exact call | false call | passes |
|---|---|---|---|---|---|---|---|---|
| S0 greedy | 0.2814 | 0.4792 | 0.255927 | 0.445 | 0.965 | 0.875 | 0.05 | no |
| S1 penalty 1.1 | 0.1568 | 0.2964 | 0.161147 | 0.52 | 0.875 | 0.79 | 0.02 | no |
| S2 penalty 1.2 | 0.0269 | 0.1602 | 0.076777 | 0.55 | **0.66** | 0.575 | 0.01 | no |
| S3 penalty 1.3 | 0.0151 | 0.1537 | 0.031349 | 0.595 | **0.43** | 0.36 | 0.00 | no |
| S4 no-repeat 4-gram | 0.0610 | 0.3428 | 0.064597 | 0.48 | **0.00** | 0.00 | 0.00 | no |
| S5 penalty 1.2 + 4-gram | 0.0259 | 0.1794 | 0.019364 | 0.57 | **0.00** | 0.00 | 0.00 | no |

Gates (limits 0.10593 / 0.5977 / ≥ 0.8 / ≤ 0.1): **G0 pass** (S0 reproduces EXP-016 exactly),
**G_weights pass**, **no setting selected → PASS = false**.

## Reading
- Repetition penalty 1.2 fixes repetition in plain replies: harness 0.2814 → 0.0269, chat 0.2559 → 0.0768,
  both under the limit, and the model ends its own reply more often (0.445 → 0.55).
- The same penalty breaks tool calls (0.965 → 0.66 at 1.2, 0.43 at 1.3). The penalty covers prompt tokens,
  so the model is pushed away from copying tool names, argument keys and the JSON punctuation it must repeat.
- A 4-gram ban makes valid tool calls impossible (0.00): a call has to reproduce 4-token spans from the tool list.
- So no single decoding setting serves both chat and tools. The evidence points to applying the penalty only to
  free-text replies and decoding tool calls plainly; that is a new experiment, not a re-reading of this one.
