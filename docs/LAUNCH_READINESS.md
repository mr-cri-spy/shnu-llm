# SHNU GPT — launch readiness (private release)

Status on 2026-12-26. "Launch" here means a **private** release: weights in the private Hugging Face repo
`Kirancrispy/shnu-gpt`, served by `shnu serve --hf-repo`. Making the repo public, a public demo or any
announcement is a separate decision for the owner.

## Checklist
| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Weights and tokenizer in the private HF repo, verified against `export_manifest.json` | **Done** (2026-12-26) | Kaggle `shnu gpt decoding` version 12: `PUSH DONE`, revision `dd5305b88ed57079417201d49076714425bc142e`, repo private. model.safetensors `90ed6e1f…`, tokenizer `1bf9397a…` (registered), checkpoint `f12c8682…`, 125,559,552 parameters, round-trip logits equal; downloaded again and loaded from the Hub. |
| 2 | Model passes its registered gates with routed decoding | **Done** | EXP-018 PASS: chat repetition 0.080 (limit 0.106), valid calls 0.965, exact 0.875, false calls 0.05 (`EXP-018_RESULTS.md`) |
| 3 | Chat endpoint serving from HF, tested end to end | **Fix in this PR, re-run pending** | Version 12 served revision `dd5305b` from the Hub; health ok and the plain request answered, but the tool request failed: the model wrote `{"city": Mysore}` (no quotes), so no valid call came back. `/chat` now decodes calls against the listed schema by default (`guided_calls`, `shnu_llm.guided`, EXP-025), which forces the quotes a string value needs. The push kernel re-runs the same check (`SERVE OK`). |
| 4 | This note, with honest limits | Done | below, and `MODEL_CARD_SHNU_GPT.md` |

`HF_TOKEN` is set in the Kaggle notebook (2026-12-26), so each re-run of the push kernel uploads, verifies and
serves without further setup.

## What ships
EXP-016 fine-tune of the EXP-010 base (125.6M parameters, trained from scratch), 512-token context, served
with routed decoding (EXP-018) and, in `/chat`, schema-guided tool calls (EXP-025): a call that closes is valid
JSON for a listed tool, with every required argument and values of the declared type. License CC BY-SA 3.0 (because of Dolly).

## Honest limits
- 125M parameters: facts, arithmetic and reasoning are often wrong. Not for advice.
- Tool calls on the tools it was trained on (glaive style): 87.5% exact, 3.5% invalid, 5% false calls on
  requests that need no tool (free decoding, EXP-018). Guided calls remove invalid JSON and unknown names or keys,
  but not wrong values. Validate every call before running it.
- Unfamiliar tools: weak. Public BFCL v4 numbers (simplified checker, SHNU's own prompt format, not the official
  leaderboard): simple_python 0.183, irrelevance 0.449 (EXP-021).
- English only; 512 tokens, so long tool lists do not fit.

## In progress (not in this release)
- EXP-023 (FAIL, `EXP-023_RESULTS.md`): a 1024-token hand-off model. Hand-off works (passes on 97% of requests
  whose tool is missing; BFCL irrelevance 0.76) and chat holds (repetition 0.070), but call accuracy on
  unfamiliar tools stays low (BFCL simple_python 0.25, ToolACE held-out exact 0.23). It does not replace the
  release model.
- EXP-024 (FAIL, `EXP-024_RESULTS.md`): a second epoch does not raise call accuracy and costs general text
  (BPB +0.058). A third to two thirds of missed calls broke the tool's own schema.
- EXP-025 (running, PR 29): schema-guided call decoding measured at scale on EXP-023's weights.
