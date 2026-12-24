# SHNU GPT — launch readiness (private release)

Status on 2026-12-24. "Launch" here means a **private** release: weights in the private Hugging Face repo
`Kirancrispy/shnu-gpt`, served by `shnu serve --hf-repo`. Making the repo public, a public demo or any
announcement is a separate decision for the owner.

## Checklist
| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Weights and tokenizer in the private HF repo, verified against `export_manifest.json` | **Blocked on the owner**: the Kaggle secret `HF_TOKEN` is not set | Repo created private with the model card (README). `scripts/kaggle/push_shnu_gpt_hf.py` exports, uploads, downloads and verifies. |
| 2 | Model passes its registered gates with routed decoding | **Done** | EXP-018 PASS: chat repetition 0.080 (limit 0.106), valid calls 0.965, exact 0.875, false calls 0.05 (`EXP-018_RESULTS.md`) |
| 3 | Chat endpoint serving from HF, tested end to end | **Code ready, runs with item 1** | `--hf-repo/--hf-revision` (CI: fake Hub, tampered download refused). The push kernel then serves the uploaded revision and checks `/chat` with one tool request and one plain request (`SERVE OK`). |
| 4 | This note, with honest limits | Done | below, and `MODEL_CARD_SHNU_GPT.md` |

When the owner adds `HF_TOKEN` (Kaggle: notebook → Add-ons → Secrets → Add Secret, name `HF_TOKEN`, a write
token, ticked for the notebook), one free Kaggle run completes items 1 and 3.

## What ships
EXP-016 fine-tune of the EXP-010 base (125.6M parameters, trained from scratch), 512-token context, served
with routed decoding (EXP-018). License CC BY-SA 3.0 (because of Dolly).

## Honest limits
- 125M parameters: facts, arithmetic and reasoning are often wrong. Not for advice.
- Tool calls on the tools it was trained on (glaive style): 87.5% exact, 3.5% invalid, 5% false calls on
  requests that need no tool. Validate every call before running it.
- Unfamiliar tools: weak. Public BFCL v4 numbers (simplified checker, SHNU's own prompt format, not the official
  leaderboard): simple_python 0.183, irrelevance 0.449 (EXP-021).
- English only; 512 tokens, so long tool lists do not fit.

## In progress (not in this release)
- EXP-023 (FAIL, `EXP-023_RESULTS.md`): a 1024-token hand-off model. Hand-off works (passes on 97% of requests
  whose tool is missing; BFCL irrelevance 0.76) and chat holds (repetition 0.070), but call accuracy on
  unfamiliar tools stays low (BFCL simple_python 0.25, ToolACE held-out exact 0.23). It does not replace the
  release model.
- EXP-024 (running): EXP-023 trained for two epochs, with per-case error types to pick the next change.
