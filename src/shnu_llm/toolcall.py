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
