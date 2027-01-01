# SHNU GPT — launch readiness (private release)

Status on 2027-01-01. "Launch" here means a **private** release: weights in the private Hugging Face repo
`Kirancrispy/shnu-gpt`, served by `shnu serve --hf-repo`. Making the repo public, a public demo or any
announcement is a separate decision for the owner.

## 2027-01-01: SHNU GPT + tool-call model

SHNU GPT (125M, trained from scratch) writes every reply. Tool decisions and calls come from a tool-call model
fine-tuned by Mashnu AI on an open base: Qwen2.5-0.5B-Instruct (Apache-2.0, revision `7ae5576`) with the
EXP-036 LoRA adapter. Describe it that way; do not call the tool-call model from scratch.

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Weights in the private HF repo, verified | **Done** | SHNU files unchanged since `cb3b54c`. Kaggle `shnu gpt decoding` version 27 (commit `18b4b96`) added `tool_caller/exp036_lora.pt` (sha256 checked after download), `tool_caller.json`, `exp036_result.json` and the model card: revision **`b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8`**. Repo private before and after. |
| 2 | Passes the registered gates | **Done** | EXP-036 PASS, all 7 gates (`EXP-036_RESULTS.md`): BFCL simple 0.855, irrelevance 0.817, multiple 0.80, precision 0.781, held-out exact 0.886, no-call 0.986, hand-off 0.99 (false 0.028), chat repetition 0.041 |
| 3 | `/chat` serving from HF, end to end | **Done** | Version 27 served revision `b43890a` with `--tool-model` + `--tool-adapter` from the Hub: `SERVE OK` (weather request -> `get_weather {"city": "Mysore"}` via the tool model; plain request -> text from SHNU, no call). CPU end-to-end check on 200 held-out cases (notebook `notebookbed1d2ae50` version 16): every category matches the GPU gate eval case for case (glaive 37/40, ToolACE 31, distractor 38, no-call 36, hand-off 40); 39/40 chats answered, one refused because its single message exceeds 256 tokens (by design); repetition 0.096. |
| 4 | This note, with honest limits | Done | below |

Fixes that made item 3 hold: the tool model must decode with `repetition_penalty=1.0` (Qwen's generation
config sets 1.1; left on, /chat lost 6 of 40 glaive calls to stray hand-offs), and `/chat` now drops the oldest
turns to fit SHNU's 256-token input limit instead of refusing long chats.

Serve:

    shnu serve --hf-repo Kirancrispy/shnu-gpt --hf-revision b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8 \
      --tool-model Qwen/Qwen2.5-0.5B-Instruct --tool-model-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
      --tool-adapter <downloaded tool_caller/exp036_lora.pt> --label shnu-gpt

Limits of this release: wrong argument values remain the main call error (ToolACE held-out 31/40 exact); CPU
latency is 3 to 8 s per tool turn (median); English only; SHNU answers stay 125M-quality. Left for the owner:
merge PR 37 and the experiment PRs 29 to 41; anything public.

---

## Earlier status (2026-12-26, SHNU GPT alone)

## Checklist
| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Weights and tokenizer in the private HF repo, verified against `export_manifest.json` | **Done** (2026-12-26) | Kaggle `shnu gpt decoding` version 13 (commit `813c181`): `PUSH DONE`, revision **`cb3b54c31f340b2557b7066919438a466ae4a863`**, repo private, 125,559,552 parameters, round-trip logits equal, downloaded again and loaded from the Hub. Hashes: model.safetensors `3092c34a…`, config `0cd42a74…`, tokenizer `1bf9397a…` (registered), from checkpoint `f12c8682…`. (Version 12 uploaded revision `dd5305b` from the same checkpoint; its model.safetensors hash differed, `90ed6e1f…`, though both round-trip exactly. Why the bytes differ is open.) |
| 2 | Model passes its registered gates with routed decoding | **Done** | EXP-018 PASS: chat repetition 0.080 (limit 0.106), valid calls 0.965, exact 0.875, false calls 0.05 (`EXP-018_RESULTS.md`) |
| 3 | Chat endpoint serving from HF, tested end to end | **Done** (2026-12-26) | Version 13 served revision `cb3b54c` with `shnu serve --hf-repo`: `SERVE OK`. Tool request ("weather in Mysore") returned the valid call `get_weather {"city": "Mysore"}`; plain request returned text and no call. Version 12 had failed this check (`{"city": Mysore}`, no quotes); the fix is schema-guided calls in `/chat` (`guided_calls`, default on). |
| 4 | This note, with honest limits | Done | below, and `MODEL_CARD_SHNU_GPT.md` |

`HF_TOKEN` is set in the Kaggle notebook (2026-12-26), so each re-run of the push kernel uploads, verifies and
serves without further setup. Serve the pinned revision:

    shnu serve --hf-repo Kirancrispy/shnu-gpt --hf-revision cb3b54c31f340b2557b7066919438a466ae4a863 --label shnu-gpt

What is left is the owner's: merge PR 24 (and the experiment PRs it does not depend on), and decide whether
anything becomes public.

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
