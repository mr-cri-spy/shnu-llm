---
license: cc-by-sa-3.0
language:
- en
library_name: pytorch
tags:
- from-scratch
- small-language-model
- chat
- tool-calling
- research
datasets:
- HuggingFaceFW/fineweb-edu
- OpenAssistant/oasst1
- databricks/databricks-dolly-15k
- glaiveai/glaive-function-calling-v2
pipeline_tag: text-generation
---

# SHNU GPT (125M, chat + tool calling)

> **A small research chat model.** SHNU GPT is a 125M-parameter model trained from scratch by
> Mashnu AI, then fine-tuned to chat and to call tools. It is useful for experiments and for
> simple tool-routing. Its facts are often wrong, and it must be served with the decoding
> settings below.

## Model details

| | |
|---|---|
| Architecture | Decoder-only Transformer: RoPE, RMSNorm, SwiGLU, tied input/output embeddings |
| Size | about 125.6M parameters (16 layers, 12 heads, d_model 768, vocab 16,000) |
| Context | 512 tokens |
| Tokenizer | Byte-level BPE with 16k tokens, trained from scratch (`tokenizer.json`) |
| Initialisation | Random. No pretrained weights from anyone else were used. |
| Base | EXP-010: pretrained on FineWeb-Edu to step 76,900 (FineWeb-Edu val BPB 1.021) |
| Fine-tune | EXP-016: one pass over 40,641 conversations (12.7M tokens), 5,082 steps, Kaggle 2× T4 |
| Weights | `model.safetensors`, fp32. `lm_head` is tied to `tok_emb`, so it is not stored separately. `export_manifest.json` holds the sha256 of every file and of the source checkpoint. |
| Code | <https://github.com/mr-cri-spy/shnu-llm> |

## Training data

| Data | Use | Licence |
|---|---|---|
| FineWeb-Edu | pretraining (base) | ODC-By 1.0 |
| OpenAssistant oasst1 (rev fdf72ae) | chat, 2,827 conversations | Apache-2.0 |
| databricks-dolly-15k (rev bdd27f4) | chat, 13,603 conversations | CC BY-SA 3.0 |
| glaive-function-calling-v2 (rev e7f4b64) | tool calls, 24,211 conversations | Apache-2.0 |

Because Dolly is CC BY-SA 3.0, the weights are released under CC BY-SA 3.0.

## Prompt format

```
### System:
{system text, or the tool list}

### User:
{message}

### Assistant:
```

With tools, the system turn is the tool list as JSON after the fixed tool header that
`shnu_llm.toolcall.system_prompt(tools)` writes. A tool call is the whole reply:

```
<tool_call>{"name": "get_weather", "arguments": {"city": "Mysore"}}</tool_call>
```

The tool's answer goes back as a `### Tool:` turn, and the model then replies in text.

## Decoding: use routed decoding

Plain greedy decoding makes SHNU GPT repeat itself. A repetition penalty fixes that but breaks
tool calls, because a call must copy names and JSON from the prompt. Routed decoding (EXP-018)
does both:

- the first few tokens are decoded plainly;
- if they open `<tool_call>`, the rest is plain too;
- otherwise the rest uses repetition penalty **1.2**.

This is `shnu_llm.toolcall.routed_generate`, and it is the default of the server's `/chat` endpoint.

When the request lists tools and the reply opens a call, `/chat` also decodes the call against the listed
schemas (`shnu_llm.guided`, default `guided_calls: true`): the name is chosen from the listed names, keys from
the tool's parameters (required ones before the call may close), and values by declared type (quoted strings,
numbers, booleans, enums). A call that closes is then valid JSON for a listed tool; its values can still be
wrong. This fixes failures like `{"city": Mysore}` (no quotes), seen when serving from the Hub.

## Evaluation (measured on held-out data)

| | Plain greedy | Routed, penalty 1.2 (default) |
|---|---|---|
| Chat repeated 3-gram fraction (200 held-out chats; limit 0.106) | 0.256 | **0.080** |
| Fixed-prompt repeated 3-gram fraction (limit 0.106) | 0.281 | **0.021** |
| Content-word repetition, EOS banned (limit 0.598) | 0.479 | **0.143** |
| Replies that end on their own (stop rate) | 0.445 | 0.580 |
| Valid tool call (200 call cases) | 0.965 | 0.965 |
| Right tool / exact call | 0.965 / 0.875 | 0.965 / 0.875 |
| False call (100 no-call cases) | 0.05 | 0.05 |

The routed setting passed every registered gate of EXP-018. FineWeb-Edu val BPB after the
fine-tune is 1.106 (base 1.021). Full records: `docs/experiments/EXP-016_RESULTS.md` and
`EXP-018_RESULTS.md` in the code repo.

## Known limits

- 125M parameters: facts, arithmetic and reasoning are often wrong. Do not use it for advice.
- Under plain greedy decoding it repeats itself; always serve with routed decoding.
- 12.5% of tool calls do not match the expected call exactly (3.5% are invalid, the rest have a
  wrong argument), and 5% of replies that should be text are tool calls. Validate every call before running it.
- It ends 58% of chat replies on its own; set `max_new_tokens`.
- English only, 512-token context.
- Two preference-tuning attempts (EXP-019, EXP-020) did not fix plain-greedy repetition without
  hurting tool calls, so they are not part of this release.

## Use

```bash
git clone https://github.com/mr-cri-spy/shnu-llm && cd shnu-llm
pip install -e . huggingface_hub safetensors
export HF_TOKEN=...   # this repo is private: a read token for an account with access
shnu serve --hf-repo Kirancrispy/shnu-gpt --hf-revision cb3b54c31f340b2557b7066919438a466ae4a863 --label shnu-gpt
```

```bash
curl -s localhost:8000/chat -d '{"messages": [{"role": "user", "content": "Weather in Mysore?"}],
  "tools": [{"name": "get_weather", "parameters": {"city": "string"}}]}'
```

The server checks every downloaded file against `export_manifest.json` before loading it.
