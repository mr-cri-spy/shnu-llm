---
license: cc-by-sa-3.0
language:
- en
library_name: pytorch
tags:
- from-scratch
- small-language-model
- research
datasets:
- Salesforce/wikitext
pipeline_tag: text-generation
---

# SHNU-LLM v0.2.1 (candidate)

> **This is a research base model, not an assistant.** SHNU-LLM is a 34M-parameter language model
> trained from scratch. It continues text. It does not follow instructions, and its facts are
> often wrong.

v0.2.1 is v0.2.0 plus a short fine-tune with a decaying learning rate (1,000 steps). The fine-tune
used token-level unlikelihood training (Welleck et al., 2019). It passed the pre-registered EXP-006 gates:
validation loss did not get worse, and greedy-decoding repetition went down.

## Model details

| | |
|---|---|
| Architecture | Decoder-only Transformer: RoPE, RMSNorm, SwiGLU, tied input/output embeddings |
| Parameters | 33,890,816 (8 layers, 8 heads, d_model 512, d_ff 1408, vocab 16,000) |
| Context | 512 tokens |
| Tokenizer | Byte-level BPE with 16k tokens, trained from scratch (`tokenizer.json`) |
| Initialisation | Random. No pretrained weights were used at any stage. |
| Base | v0.2.0 (20,000 steps on WikiText-103), weights sha256 `9b472cf1…cf7e` |
| Fine-tune | 1,000 steps × 32 × 512 tokens, LR 3e-5 → 3e-6 (warmup 50, cosine), seed 2026, Kaggle T4 (1,315 s) |
| Weights | `model.safetensors`, fp32. `lm_head` is tied to `tok_emb`, so it is not stored separately. The source checkpoint sha256 is `cac63c93…acf35`. |
| Code | <https://github.com/mr-cri-spy/shnu-llm> (MIT) |

## Evaluation (measured, EXP-006)

All numbers below come from `evaluation/results/exp006/exp006_eval.json`, produced by
`scripts/run_exp006.py` on CPU with seed 1337 and 100 eval iterations. Data is the WikiText-103
validation stream (1,181,773 tokens, 5,203,841 UTF-8 bytes).

| Metric | v0.2.0 | **v0.2.1** | Gate | Result |
|---|---|---|---|---|
| Validation loss | 3.175355 | **3.170830** | — | |
| Perplexity | 23.9353 | **23.8273** | — | |
| Bits per byte | 1.040344 | **1.038861** | ≤ 1.040343 | pass |
| Repeated 3-gram fraction, greedy, 80 new tokens | 0.0963 | **0.0225** | ≤ 0.10593 | pass |
| Content-word repetition, EOS banned (forced 80 tokens) | 0.6907 | **0.5977** | ≤ 0.6562 | pass |
| Distinct-2, EOS banned | 0.3971 | **0.4487** | — | |

### Read these numbers honestly

- The loss gain is small (−0.0045 nats). It comes from a single fine-tune seed and 100 eval batches,
  so treat it as "no regression", not as a clear improvement.
- The model still loops on long greedy continuations. With EOS banned, about 60% of content words
  repeat. Use sampling with `repetition_penalty≈1.2` (the CLI and server default) for anything
  longer than a sentence.
- EXP-005 was the same recipe with a different seed and a stricter gate (≤ 0.4884), and it did
  **not** pass. Results:
  `docs/experiments/EXP-005_RESULTS.md`, `docs/experiments/EXP-006_RESULTS.md`.
- Perplexity uses the SHNU 16k tokenizer, so it cannot be compared with models that use other tokenizers.

## How to use

```python
import json, torch
from safetensors.torch import load_file
from shnu_llm import ShnuConfig, ShnuLM          # pip install -e . from the GitHub repo
from tokenizers import Tokenizer

cfg = ShnuConfig(**json.load(open("config.json")))
model = ShnuLM(cfg)
model.load_state_dict(load_file("model.safetensors"), strict=False)  # lm_head is tied
model.eval()
tok = Tokenizer.from_file("tokenizer.json")
```

You can also run `scripts/export_hf.py`. It exports the checkpoint, then loads the result back and
checks that the logits match exactly.

## Intended use

- Research on small-model pretraining, evaluation, and degeneration (repetition).
- A fixture for testing SHNU tooling: the loader, server, quantization and ONNX export.

**Out of scope:** chatbots and assistants, factual question answering, advice, and any
user-facing or safety-relevant use without further training and evaluation.

## Training data and licence

| Dataset | Used for | Licence |
|---|---|---|
| WikiText-103 (raw), `Salesforce/wikitext` | v0.2.0 pretraining and the v0.2.1 fine-tune | CC BY-SA 3.0 |

The weights are derived from Wikipedia text, so this card declares CC BY-SA 3.0 for the weights.
The code is MIT. Check the attribution and share-alike obligations before you redistribute.

## Limitations and risks

- 34M parameters trained on about 100M tokens of encyclopedic text. The output looks fluent but is
  often wrong or incoherent, and the model makes things up freely.
- English only, in a Wikipedia style. There is no safety tuning and no refusal behaviour.
- Not evaluated for toxicity, bias, memorisation or privacy leakage.
