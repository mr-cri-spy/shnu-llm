# EXP-018 results: routed reply decoding on SHNU GPT

**Verdict: PASS.** Selected setting: **R1** (plain greedy for tool calls, repetition penalty 1.2 for every other reply).

Run: Kaggle notebook `kirancrispy/shnu-gpt-decoding` version 2 (scriptVersionId 387150571), 2× T4, 1582.7 s,
commit `8eeb47a616975e3f67b0fc80061c748e0c490332`. Tests first: 11 passed. Val set reproduced EXP-016 (2283 conversations, 834,357 tokens).
Weights: `exp016_sft.pt` from notebook `shnu gpt` (read only).

| Setting | Harness rep (≤ 0.10593) | Content-word rep (≤ 0.5977) | Chat rep (≤ 0.10593) | Stop rate | Valid call (≥ 0.8) | Right tool | Exact call | False call (≤ 0.1) | Passes |
|---|---|---|---|---|---|---|---|---|---|
| S0 plain (EXP-017) | 0.2814 | 0.4792 | 0.2559 | 0.445 | 0.965 | 0.965 | 0.875 | 0.05 | no |
| R1 route 1.2 | **0.0209** | **0.1428** | **0.0803** | 0.58 | **0.965** | 0.965 | 0.875 | **0.05** | **yes** |
| R2 route 1.3 | 0.0302 | 0.1295 | 0.0313 | 0.57 | 0.965 | 0.965 | 0.875 | 0.05 | yes |

Gate verdict: G0 true, G_weights true, selected R1, PASS true.

## Reading
- Routing keeps every tool-call number identical to plain greedy (0.965 / 0.965 / 0.875 / 0.05): the penalty never touches a reply that opens with `<tool_call>`.
- For other replies the penalty cuts chat repetition from 0.256 to 0.080 (R1) and harness repetition from 0.281 to 0.021.
- R1 is selected as the registered rule (lowest penalty that passes). R2 repeats less in chat but has no tool-call advantage.

## What this means
SHNU GPT's serving default is routed decoding with penalty 1.2 (the `/chat` endpoint in PR #20 already defaults to it).
The weights still repeat under plain greedy; EXP-019 (DPO) tests whether training can fix that without the decoding rule.
