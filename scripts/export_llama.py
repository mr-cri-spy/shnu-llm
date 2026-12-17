#!/usr/bin/env python3
"""Export a SHNU checkpoint as a standard Hugging Face Llama folder (for mobile runtimes).

The output loads as ``LlamaForCausalLM`` and is the input format of llama.cpp's
``convert_hf_to_gguf.py``, which produces the GGUF file that phone apps built on
llama.cpp run. See docs/MOBILE.md for the full path and its limits.

Output folder:
  model.safetensors        weights in Llama names; q/k rows permuted to half-split RoPE;
                           the tied output head is omitted (tie_word_embeddings=true)
  config.json              LlamaForCausalLM config
  generation_config.json   bos / eos / pad ids
  tokenizer.json           the SHNU byte-level BPE tokenizer (copied)
  tokenizer_config.json    PreTrainedTokenizerFast settings
  export_manifest.json     sha256 of inputs and outputs, and the verification result

Verification (always run, no extra packages): the mapped weights are run through an
independent plain-PyTorch implementation of the Hugging Face Llama forward pass and
must reproduce the SHNU model's logits (max abs difference <= 1e-4 in float32).
If ``transformers`` is installed, ``LlamaForCausalLM`` itself is checked as well.

Usage:
  python scripts/export_llama.py --ckpt checkpoint_best.pt --tokenizer shnu_bpe.json \\
      --out shnu-llama [--config configs/v0.2.json] [--dtype float16] \\
      [--expect-ckpt-sha SHA] [--expect-tokenizer-sha SHA]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm.llama_compat import llama_config, reference_forward, to_llama_state_dict  # noqa: E402

TOLERANCE = 1e-4
ARCH_KEYS = ("vocab_size", "n_layers", "n_heads", "n_kv_heads", "d_model", "d_ff",
             "block_size", "rope_theta", "tie_embeddings")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def max_logit_diff(model, lsd, lcfg, n_tokens: int = 64) -> float:
    n = min(n_tokens, model.cfg.block_size)
    x = (torch.arange(n) * 7919).remainder(model.cfg.vocab_size).unsqueeze(0)
    with torch.no_grad():
        ref = model(x)[0]
    got = reference_forward(lsd, lcfg, x)
    return float((ref - got).abs().max())


def transformers_check(out_dir: str, model) -> float | None:
    try:
        from transformers import LlamaForCausalLM
    except ImportError:
        return None
    hf = LlamaForCausalLM.from_pretrained(out_dir, torch_dtype=torch.float32).eval()
    n = min(64, model.cfg.block_size)
    x = (torch.arange(n) * 7919).remainder(model.cfg.vocab_size).unsqueeze(0)
    with torch.no_grad():
        return float((model(x)[0] - hf(x).logits).abs().max())


def main(argv=None) -> int:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description="Export SHNU to Hugging Face Llama format.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=os.path.join(ROOT, "configs", "v0.2.json"))
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--expect-ckpt-sha")
    p.add_argument("--expect-tokenizer-sha")
    a = p.parse_args(argv)

    ck_sha, tok_sha = sha256(a.ckpt), sha256(a.tokenizer)
    for name, got, want in (("checkpoint", ck_sha, a.expect_ckpt_sha),
                            ("tokenizer", tok_sha, a.expect_tokenizer_sha)):
        if want and got != want:
            print(f"{name} sha256 mismatch: got {got}, expected {want}", file=sys.stderr)
            return 2
    if os.path.exists(a.out) and os.listdir(a.out):
        print(f"{a.out} is not empty; refusing to overwrite", file=sys.stderr)
        return 2

    cfg = S.ShnuConfig(**json.load(open(a.config)))
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    if isinstance(blob, dict) and isinstance(blob.get("config"), dict):
        saved = blob["config"]
        diff = {k: (saved.get(k), getattr(cfg, k)) for k in ARCH_KEYS
                if k in saved and saved.get(k) != getattr(cfg, k)}
        if diff:
            print(f"checkpoint architecture differs from --config: {diff}", file=sys.stderr)
            return 2

    tok = Tokenizer.from_file(a.tokenizer)
    if tok.get_vocab_size() != cfg.vocab_size:
        print(f"tokenizer vocab {tok.get_vocab_size()} != model vocab {cfg.vocab_size}", file=sys.stderr)
        return 2
    ids = {t: tok.token_to_id(f"<{t}>") for t in ("bos", "eos", "pad", "unk")}
    if any(v is None for v in ids.values()):
        print(f"tokenizer lacks a special token: {ids}", file=sys.stderr)
        return 2

    model = S.ShnuLM(cfg)
    model.load_state_dict(sd)
    model.eval()
    lsd = to_llama_state_dict(model.state_dict(), cfg)
    lcfg = llama_config(cfg, ids["bos"], ids["eos"], ids["pad"], a.dtype)
    diff = max_logit_diff(model, lsd, lcfg)
    if not diff <= TOLERANCE:
        print(f"mapped weights do not reproduce SHNU logits (max diff {diff:.3e})", file=sys.stderr)
        return 3

    os.makedirs(a.out, exist_ok=True)
    dt = torch.float16 if a.dtype == "float16" else torch.float32
    save_file({k: v.to(dt) for k, v in lsd.items()}, os.path.join(a.out, "model.safetensors"),
              metadata={"format": "pt"})
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(lcfg, f, indent=2)
    with open(os.path.join(a.out, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": ids["bos"], "eos_token_id": ids["eos"],
                   "pad_token_id": ids["pad"]}, f, indent=2)
    shutil.copyfile(a.tokenizer, os.path.join(a.out, "tokenizer.json"))
    with open(os.path.join(a.out, "tokenizer_config.json"), "w") as f:
        json.dump({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<bos>",
                   "eos_token": "<eos>", "pad_token": "<pad>", "unk_token": "<unk>",
                   "model_max_length": cfg.block_size, "add_bos_token": False,
                   "add_eos_token": False}, f, indent=2)

    hf_diff = transformers_check(a.out, model) if a.dtype == "float32" else None
    if hf_diff is not None and not hf_diff <= TOLERANCE:
        print(f"LlamaForCausalLM logits differ (max diff {hf_diff:.3e})", file=sys.stderr)
        return 3

    files = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
             "tokenizer_config.json")
    manifest = {
        "format": "huggingface-llama",
        "inputs": {"checkpoint_sha256": ck_sha, "tokenizer_sha256": tok_sha,
                   "shnu_config": dataclasses.asdict(cfg)},
        "outputs": {f: sha256(os.path.join(a.out, f)) for f in files},
        "dtype": a.dtype,
        "n_params": model.num_params() if hasattr(model, "num_params") else None,
        "verification": {"reference_forward_max_abs_diff": diff, "tolerance": TOLERANCE,
                         "transformers_max_abs_diff": hf_diff},
    }
    with open(os.path.join(a.out, "export_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(json.dumps(manifest["verification"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
