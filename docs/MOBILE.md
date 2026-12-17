# Running SHNU on a phone

Goal: the model runs on the phone itself, offline, with no server and no hosted LLM.

## The path
SHNU's block is already Llama-shaped (RMSNorm, rotary embeddings, SwiGLU, optional
grouped-query attention, tied embeddings). So instead of writing a mobile runtime, SHNU is
exported to the standard Llama layout and handed to tools that already run Llama-family
models on phones.

```
SHNU checkpoint (.pt)
  -> scripts/export_llama.py         Hugging Face Llama folder (this repo, tested)
  -> llama.cpp convert_hf_to_gguf.py  GGUF file            (owner's machine, not run here)
  -> llama.cpp llama-quantize          Q8_0 or Q4_K_M GGUF  (owner's machine, not run here)
  -> a phone app built on llama.cpp    runs on Android/iOS  (owner's device)
```

What this repo verifies, on every CI run (`tests/test_llama_export.py`):
- the weight mapping, including the q/k row permutation that converts SHNU's interleaved
  rotary convention to Llama's half-split one, reproduces SHNU's logits within 1e-4 through an
  independent plain-PyTorch Llama forward pass, for plain and grouped-query attention;
- dropping the permutation breaks that match (so the check is real);
- the export script's outputs, hashes, and refusals (non-empty folder, architecture mismatch).
If `transformers` is installed, `LlamaForCausalLM` itself is compared too; CI does not install
it, so that test is skipped there.

## Size on the phone (estimate, not measurement)
For the v0.2 architecture (33,890,816 parameters):

| Format | Approx. bits per weight | Approx. file size |
|---|---|---|
| float16 | 16 | 68 MB |
| GGUF Q8_0 | 8.5 | 36 MB |
| GGUF Q4_K_M | ~4.8 | 20-22 MB |

Any phone from the last several years can hold and run a model this size. Speed on a given
phone is unmeasured.

## Steps for the owner (not run in this repo)
1. `python scripts/export_llama.py --ckpt <checkpoint> --tokenizer <shnu_bpe.json> --out shnu-llama`
2. In a llama.cpp checkout: `python convert_hf_to_gguf.py shnu-llama --outfile shnu-f16.gguf`.
   SHNU's tokenizer is GPT-2-style byte-level BPE with its own 16k vocabulary. llama.cpp
   recognises tokenizers by a hash list, so the converter will likely stop with "BPE
   pre-tokenizer was not recognized". The fix is one entry mapping SHNU's hash (the converter
   prints it) to the `gpt-2` pre-tokenizer. That has to be checked on the first real export.
3. `llama-quantize shnu-f16.gguf shnu-q8_0.gguf Q8_0`
4. Check on a computer first: `llama-cli -m shnu-q8_0.gguf -p "The history of"`; its output
   should read like the SHNU harness samples for the same checkpoint.
5. Copy the GGUF to the phone and open it in a llama.cpp-based app, or build llama.cpp's own
   Android example.

Alternatives already in the repo: ONNX export (`src/shnu_llm/onnx_export.py`, roadmap 1.6) and
int8 dynamic quantization (roadmap 1.5) suit a custom app using ONNX Runtime Mobile.

## Honest limits
- Running on a phone is not the same as being useful on a phone. v0.2.0 is a 34M research model
  trained on WikiText-103 (BPB 1.040); it continues text and is not an assistant. A useful phone
  assistant needs the scale run (Phase 3) and instruction tuning (Phase 4) first.
- The GGUF conversion, quantization quality loss and phone speed are all unmeasured until the
  owner runs steps 2-5 on a real checkpoint.
- Exporting a released checkpoint reads the owner's weights, which needs the owner's go-ahead.
