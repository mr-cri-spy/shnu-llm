"""Decoder-only Transformer (RoPE, RMSNorm, SwiGLU) implemented from scratch."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ShnuConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def build_rope_cache(block_size: int, head_dim: int, theta: float, device, dtype, scale: float = 1.0):
    """cos/sin tables. ``scale`` > 1 is linear position interpolation (Chen et al. 2023, EXP-022):
    position p is rotated as p / scale, so a model trained at block_size / scale sees no new angles."""
    if scale <= 0:
        raise ValueError("rope scale must be positive")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(block_size, device=device).float() / scale
    freqs = torch.outer(t, inv_freq)              # (T, head_dim/2)
    cos = freqs.cos()[None, None, :, :]            # (1,1,T,hd/2)
    sin = freqs.sin()[None, None, :, :]
    return cos.to(dtype), sin.to(dtype)


def apply_rope(x, cos, sin, offset: int = 0):
    # x: (B, n_heads, T, head_dim); offset = absolute position of x[..., 0, :]
    T = x.size(2)
    cos, sin = cos[:, :, offset:offset + T, :], sin[:, :, offset:offset + T, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    rx1 = x1 * cos - x2 * sin
    rx2 = x1 * sin + x2 * cos
    out = torch.stack((rx1, rx2), dim=-1).flatten(-2)
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ShnuConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, past=None, offset: int = 0, use_cache: bool = False):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin, offset)
        k = apply_rope(k, cos, sin, offset)
        if past is not None:                                 # KV-cache: keys are stored post-RoPE
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        present = (k, v) if use_cache else None             # un-repeated KV heads
        if self.n_kv_heads != self.n_heads:                 # GQA: expand KV heads
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # scaled dot-product attention with causal mask (PyTorch primitive)
        if past is None:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            S = k.size(2)
            mask = torch.ones(T, S, dtype=torch.bool, device=q.device).tril(diagonal=S - T)
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        out = self.o_proj(y)
        return (out, present) if use_cache else out


class SwiGLU(nn.Module):
    def __init__(self, cfg: ShnuConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    def __init__(self, cfg: ShnuConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, past=None, offset: int = 0, use_cache: bool = False):
        if use_cache:
            a, present = self.attn(self.attn_norm(x), cos, sin, past, offset, True)
        else:
            a, present = self.attn(self.attn_norm(x), cos, sin), None
        x = x + a                                        # residual
        x = x + self.ffn(self.ffn_norm(x))               # residual
        return (x, present) if use_cache else x


class ShnuLM(nn.Module):
    def __init__(self, cfg: ShnuConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight       # weight tying
        # rope cache (registered as buffer, rebuilt for device/dtype at runtime)
        self._cos = None
        self._sin = None
        self.apply(self._init_weights)
        # scaled init for residual projections (GPT-2 style)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, device, dtype):
        if self._cos is None or self._cos.device != device or self._cos.dtype != dtype:
            self._cos, self._sin = build_rope_cache(
                self.cfg.block_size, self.cfg.head_dim, self.cfg.rope_theta, device, dtype,
                getattr(self.cfg, "rope_scale", 1.0))
        return self._cos, self._sin

    def hidden_states(self, idx):
        """Final-layer hidden states after the final norm, shape (B, T, d_model).
        Same computation as ``forward`` up to (not including) ``lm_head``."""
        B, T = idx.shape
        assert T <= self.cfg.block_size, "sequence longer than block_size"
        x = self.drop(self.tok_emb(idx))
        cos, sin = self._rope(x.device, x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm_f(x)

    def forward(self, idx, targets=None, past_kv=None, use_cache: bool = False,
                label_smoothing: float = 0.0):
        """Default call returns ``(logits, loss)``. With ``use_cache=True`` returns
        ``(logits, loss, present_kv)``; ``past_kv`` is the per-layer list from a
        previous call and ``idx`` then holds only the new tokens."""
        B, T = idx.shape
        offset = 0 if past_kv is None else past_kv[0][0].size(2)
        assert offset + T <= self.cfg.block_size, "sequence longer than block_size"
        x = self.drop(self.tok_emb(idx))
        cos, sin = self._rope(x.device, x.dtype)
        present_kv = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            if use_cache:
                x, pr = block(x, cos, sin, None if past_kv is None else past_kv[i], offset, True)
                present_kv.append(pr)
            else:
                x = block(x, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=-100, label_smoothing=label_smoothing)
        if use_cache:
            return logits, loss, present_kv
        return logits, loss

    # ----- 10. PARAMETER COUNT -----
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding and self.cfg.tie_embeddings:
            n -= self.tok_emb.weight.numel()   # counted once due to tying
        return n

    def param_breakdown(self) -> dict:
        d = {}
        d["embedding"] = self.tok_emb.weight.numel()
        d["blocks"] = sum(p.numel() for b in self.blocks for p in b.parameters())
        d["final_norm"] = sum(p.numel() for p in self.norm_f.parameters())
        d["lm_head"] = 0 if self.cfg.tie_embeddings else self.lm_head.weight.numel()
        d["total"] = self.num_params()
        return d

    # ----- 16. GENERATION (our own) -----
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None, top_p: Optional[float] = None,
                 eos_id: Optional[int] = None, use_cache: bool = False,
                 stop_fn=None, repetition_penalty: float = 1.0,
                 no_repeat_ngram_size: int = 0):
        """Autoregressive sampling. ``use_cache=True`` reuses per-layer K/V (exact
        parity with the default path; see tests/test_kv_cache.py). Once the
        sequence exceeds ``block_size`` it falls back to the sliding-window
        re-encode, because RoPE positions restart at 0 for every window."""
        self.eval()
        past = None
        # Per-row EOS tracking: once a row emits eos_id it is finished and is
        # padded with eos_id; generation stops when every row is finished.
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        for _ in range(max_new_tokens):
            if stop_fn is not None and stop_fn():      # cooperative cancel (server timeouts)
                break
            idx_cond = idx[:, -self.cfg.block_size:]
            if use_cache and idx.size(1) <= self.cfg.block_size:
                if past is None:
                    logits, _, past = self(idx_cond, use_cache=True)
                else:
                    logits, _, past = self(idx[:, -1:], past_kv=past, use_cache=True)
            else:
                past = None
                logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if repetition_penalty != 1.0 or no_repeat_ngram_size > 0:
                logits = apply_repetition_controls(logits.clone(), idx, repetition_penalty,
                                                   no_repeat_ngram_size)
            if temperature <= 0:                        # greedy
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                if top_p is not None:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    mask = cum - probs > top_p
                    sorted_logits[mask] = -float("inf")
                    logits = torch.full_like(logits, -float("inf")).scatter(
                        1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            if eos_id is not None:
                next_id = torch.where(finished[:, None],
                                      torch.full_like(next_id, eos_id), next_id)
                finished = finished | (next_id[:, 0] == eos_id)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and finished.all():
                break
        return idx


def apply_repetition_controls(logits, idx, repetition_penalty: float = 1.0,
                              no_repeat_ngram_size: int = 0):
    """Decoding-only repetition controls (EXP-002). Defaults (1.0 / 0) are no-ops.

    - repetition_penalty (CTRL style): logits of tokens already in the sequence are divided
      by the penalty if positive, multiplied if negative.
    - no_repeat_ngram_size n>0: forbids any token that would complete an n-gram already
      present in the sequence (set to -inf).
    ``logits`` is [B, V]; ``idx`` is [B, T] (full history, not windowed).
    """
    if repetition_penalty != 1.0:
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        seen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, idx, True)
        pen = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
        logits = torch.where(seen, pen, logits)
    n = no_repeat_ngram_size
    if n > 0 and idx.size(1) >= n:
        for b in range(idx.size(0)):
            seq = idx[b].tolist()
            prefix = tuple(seq[len(seq) - (n - 1):]) if n > 1 else ()
            banned = {seq[i + n - 1] for i in range(len(seq) - n + 1)
                      if tuple(seq[i:i + n - 1]) == prefix}
            if banned:
                logits[b, list(banned)] = -float("inf")
    return logits
