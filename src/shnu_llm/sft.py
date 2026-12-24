"""Supervised fine-tuning data plumbing (CPU-testable; no training is run here).

The tokenizer vocabulary is frozen (16k, specials ``<pad> <unk> <bos> <eos>``), so the chat
template uses plain-text role markers rather than new special tokens. A conversation is::

    <bos>### System:\\n{text}\\n\\n### User:\\n{text}\\n\\n### Assistant:\\n{text}<eos>

Loss is computed ONLY on assistant content and the ``<eos>`` that ends each assistant turn;
everything else (role headers, system/user text, padding) gets label ``IGNORE_INDEX``.
Labels are returned already shifted to match ``ShnuLM.forward(idx, targets)``.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch

IGNORE_INDEX = -100
ROLES = ("system", "user", "assistant", "tool")
_HEADER = {"system": "### System:\n", "user": "### User:\n", "assistant": "### Assistant:\n",
           "tool": "### Tool:\n"}


def validate_messages(messages: Sequence[Dict[str, str]]) -> None:
    if not messages:
        raise ValueError("conversation is empty")
    for i, m in enumerate(messages):
        if m.get("role") not in ROLES:
            raise ValueError(f"message {i}: unknown role {m.get('role')!r}")
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            raise ValueError(f"message {i}: empty or non-string content")
    if messages[0]["role"] == "system":
        rest = messages[1:]
    else:
        rest = list(messages)
    for i, m in enumerate(rest):
        # a tool result (EXP-016) takes a user turn's place, after the assistant turn that called it
        want = ("user", "tool") if i % 2 == 0 else ("assistant",)
        if m["role"] not in want or (i == 0 and m["role"] != "user"):
            raise ValueError("roles must alternate user/assistant (optional leading system)")
    if not any(m["role"] == "assistant" for m in messages):
        raise ValueError("conversation has no assistant turn to learn from")


def tokenize_conversation(tok, messages: Sequence[Dict[str, str]], block_size: int):
    """Return (input_ids, labels) of equal length <= block_size - 1, labels shifted.

    Raises ValueError if the conversation does not fit (no silent truncation: a cut
    assistant turn without <eos> would teach the model never to stop)."""
    validate_messages(messages)
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    ids: List[int] = [bos]
    train: List[bool] = [False]
    for m in messages:
        hdr = tok.encode(_HEADER[m["role"]]).ids
        body = tok.encode(m["content"].strip()).ids
        sep = tok.encode("\n\n").ids
        ids += hdr
        train += [False] * len(hdr)
        if m["role"] == "assistant":
            ids += body + [eos]
            train += [True] * (len(body) + 1)
        else:
            ids += body + sep
            train += [False] * (len(body) + len(sep))
    if len(ids) > block_size:
        raise ValueError(f"conversation is {len(ids)} tokens, exceeds block_size {block_size}")
    inp = ids[:-1]
    lab = [t if tr else IGNORE_INDEX for t, tr in zip(ids[1:], train[1:])]
    return inp, lab


def collate(batch, pad_id: int):
    """Right-pad (input_ids, labels) pairs; padding labels are IGNORE_INDEX."""
    n = max(len(i) for i, _ in batch)
    x = torch.full((len(batch), n), pad_id, dtype=torch.long)
    y = torch.full((len(batch), n), IGNORE_INDEX, dtype=torch.long)
    for r, (i, l) in enumerate(batch):
        x[r, :len(i)] = torch.tensor(i)
        y[r, :len(l)] = torch.tensor(l)
    return x, y


def render_prompt(messages: Sequence[Dict[str, str]]) -> str:
    """Text for inference: conversation so far + open assistant header (no eos)."""
    out = ""
    for m in messages:
        out += _HEADER[m["role"]] + m["content"].strip() + ("\n\n" if m["role"] != "assistant" else "")
        if m["role"] == "assistant":
            out += "\n\n"
    return out + _HEADER["assistant"]
