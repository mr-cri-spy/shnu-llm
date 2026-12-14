# Model Card — SHNU-LLM v0.2.0

> **Research model, not an assistant.** SHNU-LLM is a 34M-parameter base language model
> pretrained from scratch. It continues text. It does not follow instructions, hold a
> conversation, or give reliable facts. Do not use it for anything that matters.

## Model details

| | |
|---|---|
| Architecture | Decoder-only Transformer: RoPE, RMSNorm, SwiGLU, tied embeddings |
| Size | 33,890,816 parameters (8 layers, 8 heads, d_model 512, vocab 16,000) |
| Context | Config `configs/v0.2.json`; see that file for `block_size` |
| Tokenizer | Byte-level BPE trained from scratch on the training corpus |
| Initialisation | Random. No pretrained weights are used. |
| Code | `src/shnu_llm/` (MIT, see `LICENSE`) |
| Weights | **Not in this repository.** They are held by the owner (Kaggle); release is an owner decision (ROADMAP Phase 5). |

Source of size/arch: `docs/CUMULATIVE_PROGRESS.md` (quoting the v0.2.0 evaluation record);
`src/shnu_llm/checkpoint_safety.py::expected_param_count` checks it in code.

## Intended use

- Studying small-model pretraining, evaluation, and degeneration (repetition).
- A test fixture for the SHNU tooling (loader, server, quantization, ONNX).

**Out of scope:** assistants/chatbots, factual question answering, advice of any kind,
safety-relevant decisions, any user-facing product without further training and evaluation.

## Training data and licences

| Dataset | Used for | Licence |
|---|---|---|
| WikiText-103 (raw), HF `Salesforce/wikitext` | **v0.2.0 pretraining** | CC BY-SA 3.0 and GFDL (dual; card metadata, verified 2026-12-14, `docs/DATA_LICENCES.md`) |
| FineWeb-Edu | EXP-001 only (a failed experiment; not v0.2.0) | ODC-By 1.0, also subject to CommonCrawl Terms of Use (card, verified 2026-12-14, `docs/DATA_LICENCES.md`) |

Text is third-party; the project claims no ownership. Wikipedia-derived text carries
attribution/share-alike obligations that may extend to redistributed derivatives — confirm
with counsel before publishing weights. Pipeline: `docs/DATASET.md`.

## Metrics

All v0.2.0 numbers below are **quoted, not re-measured by an autonomous cycle**. Source:
`docs/EVALUATION_v0.2.0.md` on branches `v0.2.1-eval` / `v0.3-exp001`, as transcribed in
`docs/CUMULATIVE_PROGRESS.md`. WikiText-103, 20,000 steps.

| Metric | Value | Notes |
|---|---|---|
| Validation loss | 3.175354 | |
| Perplexity | 23.9353 | WikiText-103 validation stream, SHNU 16k tokenizer (not comparable to other tokenizers) |
| Bits per byte | 1.040343 | |
| `mean_repeated_ngram_frac` | 0.0963 | greedy, 80 new tokens, fixed prompts; v0.2.0 often emits EOS early, so this is measured over shorter text |

EXP-001 (2x data incl. FineWeb-Edu) **failed** its guardrails (BPB 1.091728 vs limit
1.06114986; repetition 0.5956 vs limit 0.10593) and did not replace v0.2.0.

Inference-engineering numbers (random-init, throughput only; say nothing about quality) are
in `docs/cycles/` with their commands.

## Limitations and risks

- 34M parameters on ~100M tokens of encyclopedic text: fluent-looking but frequently
  wrong, incoherent, or repetitive; hallucinates freely.
- Greedy decoding degenerates into repetition loops; repetition is the known weak point.
- English-only, Wikipedia-style register; no safety tuning, no refusal behaviour; can
  reproduce biases and offensive content present in web/Wikipedia text.
- No instruction tuning (planned: ROADMAP Phase 4). Not evaluated for toxicity, bias,
  memorisation, or privacy leakage.
- Server (`shnu serve`) has no authentication/TLS; it is a development tool.
