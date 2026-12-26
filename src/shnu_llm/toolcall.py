"""One tool-call format for SHNU chat models (EXP-016).

The tokenizer is frozen (no new special tokens), so a call is plain text in an assistant turn::

    <tool_call>{"name": "get_weather", "arguments": {"city": "Mysore"}}</tool_call>

The tools the model may call are listed as compact JSON in the system turn (``system_prompt``), and the
tool's answer comes back in a ``tool`` turn (``shnu_llm.sft``). ``parse_call`` is the single check used in
training data, evaluation and at inference: a reply is a call only if it is exactly one tag pair around a
JSON object with a string ``name`` and an object ``arguments``.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence

OPEN, CLOSE = "<tool_call>", "</tool_call>"
# EXP-022: the whole reply when no listed tool fits a request that needs one; the caller escalates it
HANDOFF = "<handoff/>"
SYSTEM_HEAD = ("You can call tools. To call one, reply with only "
               "<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. Tools: ")


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def format_call(name: str, arguments: Dict) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("tool name must be a non-empty string")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    return OPEN + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + CLOSE


def system_prompt(tools: Sequence[Dict]) -> str:
    return SYSTEM_HEAD + dumps(list(tools))


def tools_from_system(text: str) -> Optional[List[Dict]]:
    if not text.startswith(SYSTEM_HEAD):
        return None
    try:
        tools = json.loads(text[len(SYSTEM_HEAD):])
    except ValueError:
        return None
    return tools if isinstance(tools, list) else None


def parse_call(text: str) -> Optional[Dict]:
    """{"name", "arguments"} if ``text`` (whitespace-stripped) is exactly one well-formed call, else None."""
    t = text.strip()
    if not (t.startswith(OPEN) and t.endswith(CLOSE)) or t.count(OPEN) != 1 or t.count(CLOSE) != 1:
        return None
    try:
        obj = json.loads(t[len(OPEN):-len(CLOSE)])
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"name", "arguments"}:
        return None
    if not isinstance(obj["name"], str) or not obj["name"] or not isinstance(obj["arguments"], dict):
        return None
    return obj


def is_call(text: str) -> bool:
    return text.lstrip().startswith(OPEN)


def is_call_start(text: str) -> bool:
    """True when a reply's first tokens open a tool call (leading whitespace ignored)."""
    t = text.lstrip()
    return t.startswith(OPEN) or (len(t) >= 5 and OPEN.startswith(t))


def is_handoff(text: str) -> bool:
    """True when a reply is the hand-off tag (EXP-022), alone, whitespace ignored."""
    return text.strip() == HANDOFF


def is_plain_route(text: str) -> bool:
    """Decode the rest plainly (no repetition penalty): a tool call or a hand-off tag has started."""
    t = text.lstrip()
    return is_call_start(text) or t.startswith(HANDOFF) or (len(t) >= 5 and HANDOFF.startswith(t))


def probe_len(tok) -> int:
    """Tokens to decode plainly before deciding whether the reply is a tool call."""
    return len(tok.encode(OPEN).ids) + 1


def routed_generate(model, idx, max_new_tokens: int, tok, eos_id, repetition_penalty: float,
                    use_cache: bool = True, ban_eos: bool = False, stop_fn=None):
    """Greedy reply that routes its decoding (EXP-018).

    The first ``probe_len(tok)`` tokens are decoded plainly. If they open a tool call (or the EXP-022
    hand-off tag), the rest is
    decoded plainly too, so the call can copy tool names, keys and JSON punctuation from the prompt;
    otherwise the rest is decoded with ``repetition_penalty``. Returns only the new token ids.
    ``ban_eos`` forbids <eos> (the EOS-banned harness); it uses the uncached path.
    """
    import torch
    from .model import apply_repetition_controls

    def step_loop(x, n, pen):
        for _ in range(n):
            lg = model(x[:, -model.cfg.block_size:])[0][:, -1, :]
            lg[:, eos_id] = -float("inf")
            if pen != 1.0:
                lg = apply_repetition_controls(lg.clone(), x, pen, 0)
            x = torch.cat([x, lg.argmax(-1, keepdim=True)], 1)
        return x

    stop = {"stop_fn": stop_fn} if stop_fn is not None else {}
    start = idx.size(1)
    k = min(probe_len(tok), max_new_tokens)
    model.eval()
    with torch.no_grad():
        if ban_eos:
            x = step_loop(idx, k, 1.0)
        else:
            x = model.generate(idx, k, temperature=0, eos_id=eos_id, use_cache=use_cache, **stop)
        head = x[0, start:].tolist()
        if (not ban_eos and eos_id in head) or len(head) >= max_new_tokens:
            return head[:head.index(eos_id) + 1] if eos_id in head else head
        pen = 1.0 if is_plain_route(tok.decode(head)) else repetition_penalty
        if ban_eos:
            x = step_loop(x, max_new_tokens - k, pen)
        else:
            x = model.generate(x, max_new_tokens - k, temperature=0, eos_id=eos_id, use_cache=use_cache,
                               repetition_penalty=pen, **stop)
    return x[0, start:].tolist()
