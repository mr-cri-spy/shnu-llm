"""Map SHNU weights onto the standard Llama layout, so mobile runtimes can load them.

SHNU's block is already Llama-shaped: pre-norm RMSNorm, rotary position embeddings,
SwiGLU MLP, optional grouped-query attention, no biases, tied input/output
embeddings. Only two things differ from Hugging Face ``LlamaForCausalLM``:

1. Parameter names (``blocks.0.attn.q_proj.weight`` vs
   ``model.layers.0.self_attn.q_proj.weight``, and so on).
2. The rotary convention. SHNU rotates *adjacent* pairs of each head's dimensions
   (``x[..., ::2], x[..., 1::2]``); Hugging Face Llama rotates the first half
   against the second half (``rotate_half``). Permuting the output rows of
   ``q_proj`` and ``k_proj`` within each head turns one into the other exactly:
   new dimension ``j < d/2`` is old ``2j``, new ``j >= d/2`` is old ``2(j - d/2) + 1``.
   Attention scores are unchanged because q and k get the same permutation.

With that mapping, Llama-format tools (llama.cpp's GGUF converter and its phone
apps, MLC, ExecuTorch's Llama path) can run a SHNU checkpoint. ``reference_forward``
re-implements the Hugging Face Llama forward pass in plain PyTorch, so the mapping
can be verified without installing ``transformers``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LAYER_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn.q_proj.weight": "self_attn.q_proj.weight",
    "attn.k_proj.weight": "self_attn.k_proj.weight",
    "attn.v_proj.weight": "self_attn.v_proj.weight",
    "attn.o_proj.weight": "self_attn.o_proj.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn.w_gate.weight": "mlp.gate_proj.weight",
    "ffn.w_up.weight": "mlp.up_proj.weight",
    "ffn.w_down.weight": "mlp.down_proj.weight",
}
RMS_NORM_EPS = 1e-5  # shnu_llm.model.RMSNorm default


def rope_permutation(head_dim: int) -> torch.Tensor:
    """Row order that turns SHNU's interleaved RoPE into Llama's half-split RoPE."""
    if head_dim % 2:
        raise ValueError(f"head_dim must be even, got {head_dim}")
    return torch.cat([torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2)])


def _permute_heads(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    if w.shape[0] != n_heads * head_dim:
        raise ValueError(f"expected {n_heads * head_dim} rows, got {w.shape[0]}")
    perm = rope_permutation(head_dim)
    return w.view(n_heads, head_dim, -1)[:, perm, :].reshape(n_heads * head_dim, -1)


def to_llama_state_dict(sd: dict, cfg) -> dict:
    """Return a Hugging Face Llama state dict (tied ``lm_head`` omitted)."""
    if not cfg.tie_embeddings:
        raise ValueError("only tied-embedding SHNU models are supported")
    if "lm_head.weight" in sd and not torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"]):
        raise ValueError("lm_head.weight differs from tok_emb.weight; weights are not tied")
    out = {"model.embed_tokens.weight": sd["tok_emb.weight"],
           "model.norm.weight": sd["norm_f.weight"]}
    used = {"tok_emb.weight", "norm_f.weight", "lm_head.weight"}
    hd = cfg.head_dim
    for i in range(cfg.n_layers):
        for src, dst in _LAYER_MAP.items():
            key = f"blocks.{i}.{src}"
            w = sd[key]
            if src == "attn.q_proj.weight":
                w = _permute_heads(w, cfg.n_heads, hd)
            elif src == "attn.k_proj.weight":
                w = _permute_heads(w, cfg.n_kv_heads, hd)
            out[f"model.layers.{i}.{dst}"] = w
            used.add(key)
    extra = set(sd) - used
    if extra:
        raise ValueError(f"unmapped SHNU parameters: {sorted(extra)}")
    return {k: v.detach().contiguous().clone() for k, v in out.items()}


def llama_config(cfg, bos_id: int, eos_id: int, pad_id: int, dtype: str = "float32") -> dict:
    """Hugging Face ``config.json`` for the mapped weights."""
    if getattr(cfg, "rope_scale", 1.0) != 1.0:
        raise ValueError("rope_scale != 1 (position interpolation, EXP-022) is not exported to Llama yet")
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.d_model,
        "intermediate_size": cfg.d_ff,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "max_position_embeddings": cfg.block_size,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_theta": cfg.rope_theta,
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "torch_dtype": dtype,
    }


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _rms(x, w, eps):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


@torch.no_grad()
def reference_forward(lsd: dict, lcfg: dict, idx: torch.Tensor) -> torch.Tensor:
    """Logits from a Hugging Face Llama state dict, written out in plain PyTorch.

    Follows ``transformers``' Llama implementation: half-split RoPE with
    ``rotate_half``, ``repeat_kv`` for grouped-query attention, causal attention,
    SwiGLU MLP, final RMSNorm, tied output head.
    """
    B, T = idx.shape
    H, KV, hd = lcfg["num_attention_heads"], lcfg["num_key_value_heads"], lcfg["head_dim"]
    eps = lcfg["rms_norm_eps"]
    inv = 1.0 / (lcfg["rope_theta"] ** (torch.arange(0, hd, 2).float() / hd))
    freqs = torch.outer(torch.arange(T).float(), inv)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    x = F.embedding(idx, lsd["model.embed_tokens.weight"])
    for i in range(lcfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = _rms(x, lsd[p + "input_layernorm.weight"], eps)
        q = (h @ lsd[p + "self_attn.q_proj.weight"].T).view(B, T, H, hd).transpose(1, 2)
        k = (h @ lsd[p + "self_attn.k_proj.weight"].T).view(B, T, KV, hd).transpose(1, 2)
        v = (h @ lsd[p + "self_attn.v_proj.weight"].T).view(B, T, KV, hd).transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        if KV != H:  # transformers' repeat_kv
            k = k[:, :, None].expand(B, KV, H // KV, T, hd).reshape(B, H, T, hd)
            v = v[:, :, None].expand(B, KV, H // KV, T, hd).reshape(B, H, T, hd)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, H * hd)
        x = x + y @ lsd[p + "self_attn.o_proj.weight"].T
        h = _rms(x, lsd[p + "post_attention_layernorm.weight"], eps)
        g = F.silu(h @ lsd[p + "mlp.gate_proj.weight"].T) * (h @ lsd[p + "mlp.up_proj.weight"].T)
        x = x + g @ lsd[p + "mlp.down_proj.weight"].T
    x = _rms(x, lsd["model.norm.weight"], eps)
    return x @ lsd["model.embed_tokens.weight"].T
