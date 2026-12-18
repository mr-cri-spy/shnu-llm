"""LLM-JEPA auxiliary loss for supervised fine-tuning (EXP-011).

Reference: Huang, LeCun, Balestriero, "LLM-JEPA: Large Language Models Meet Joint Embedding
Predictive Architectures", arXiv 2509.14252 (ICLR 2026), Eq. 2::

    L = L_LLM + lambda * d(Pred(Enc(Text)), Enc(Code)),   d = 1 - cosine similarity

* Enc(x): final-layer hidden state (after the final norm) of the LAST token of x.
* Pred: tied-weight predictor: append ``k`` predictor tokens to Text and take the embedding of the
  last one (k = 0 means Pred(x) = x). The vocabulary is frozen, so the predictor token is the
  existing ``<unk>`` id, which byte-level BPE never emits for real text.
* Views for a chat conversation: Text = the rendered prompt up to the open final assistant header
  (``sft.render_prompt``); Code = ``<bos>`` + the final assistant reply + ``<eos>``.
  The two views are run in separate forward passes, so neither attends to the other.
No stop-gradient or EMA target: gradients flow through both views, as in Eq. 2.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from .sft import render_prompt, validate_messages

PRED_TOKEN = "<unk>"


def split_views(messages: Sequence[Dict[str, str]]):
    """(prompt_messages, final_reply_text). The conversation must end with an assistant turn."""
    validate_messages(messages)
    if messages[-1]["role"] != "assistant":
        raise ValueError("conversation must end with an assistant turn")
    return list(messages[:-1]), messages[-1]["content"].strip()


def view_ids(tok, messages: Sequence[Dict[str, str]], k: int, block_size: int) -> Tuple[List[int], List[int]]:
    """Token ids of (Text + k predictor tokens, Code). Raises ValueError if a view exceeds
    block_size (never truncates; such conversations are excluded from BOTH arms)."""
    if k < 0:
        raise ValueError("k must be >= 0")
    prompt, reply = split_views(messages)
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    pred = tok.token_to_id(PRED_TOKEN)
    if pred is None:
        raise ValueError(f"tokenizer has no {PRED_TOKEN} token")
    text = [bos] + tok.encode(render_prompt(prompt)).ids + [pred] * k
    code = [bos] + tok.encode(reply).ids + [eos]
    for name, ids in (("text", text), ("code", code)):
        if len(ids) > block_size:
            raise ValueError(f"{name} view is {len(ids)} tokens, exceeds block_size {block_size}")
    return text, code


def pad_views(seqs: Sequence[Sequence[int]], pad_id: int):
    """Right-pad to (B, T) LongTensor plus a (B,) tensor of true lengths."""
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, :len(s)] = torch.tensor(list(s), dtype=torch.long)
    return x, torch.tensor([len(s) for s in seqs], dtype=torch.long)


def last_token_embedding(model, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Hidden state of each row's last real token. Causal attention means right padding
    cannot affect it."""
    h = model.hidden_states(x)
    idx = (lengths - 1).to(h.device)
    return h[torch.arange(h.size(0), device=h.device), idx]


def jepa_loss(model, text_x, text_len, code_x, code_len) -> torch.Tensor:
    """Mean over the batch of 1 - cos(Pred(Enc(Text)), Enc(Code))."""
    p = last_token_embedding(model, text_x, text_len).float()
    c = last_token_embedding(model, code_x, code_len).float()
    return (1.0 - F.cosine_similarity(p, c, dim=-1)).mean()
