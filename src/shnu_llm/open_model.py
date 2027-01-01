"""EXP-031: score an open chat model (Qwen2.5-0.5B-Instruct) with the SHNU gate eval.

The SHNU cases and judge use one call format (``shnu_llm.toolcall``): a system turn that starts with
``SYSTEM_HEAD`` and lists the tools as JSON, and a call reply ``<tool_call>{"name", "arguments"}</tool_call>``.
``to_chat`` turns a SHNU case into the open model's own chat messages and tool list (for
``tokenizer.apply_chat_template(..., tools=...)``); ``from_reply`` turns its reply back into the SHNU format so
the same judge scores it. Nothing here needs transformers or a GPU.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import toolcall as TC

# The open model is told about <handoff/> in its own system turn; the judge counts any reply that is not a
# call as "not a call" on irrelevance and hand-off cases, and <handoff/> on call cases as a false hand-off.
SYSTEM = ("You are a helpful assistant. Call a tool only when one of the listed tools fits the user's request. "
          "If the request needs a tool but none of the listed tools fits it, reply with exactly <handoff/> "
          "and nothing else. If no tool is needed, answer in plain words.")
CHAT_SYSTEM = "You are a helpful assistant."
_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def _tool(t: Dict) -> Dict:
    return t if t.get("type") == "function" and isinstance(t.get("function"), dict) else {"type": "function", "function": t}


def to_chat(messages: Sequence[Dict]) -> Tuple[List[Dict], Optional[List[Dict]]]:
    """(chat messages, tools or None). A SHNU tool system turn becomes ``SYSTEM`` and the tool list; earlier
    SHNU call replies become assistant ``tool_calls``; tool turns pass through."""
    out: List[Dict] = []
    tools = None
    for k, m in enumerate(messages):
        role, content = m["role"], m.get("content") or ""
        if role == "system" and k == 0:
            listed = TC.tools_from_system(content)
            if listed is not None:
                tools = [_tool(t) for t in listed if isinstance(t, dict)]
                out.append({"role": "system", "content": SYSTEM})
            else:
                out.append({"role": "system", "content": content})
        elif role == "assistant":
            p = TC.parse_call(content)
            if p is not None:
                out.append({"role": "assistant", "content": "",
                            "tool_calls": [{"type": "function", "function": {"name": p["name"], "arguments": p["arguments"]}}]})
            else:
                out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": role, "content": content})
    if not out or out[0]["role"] != "system":
        out.insert(0, {"role": "system", "content": SYSTEM if tools is not None else CHAT_SYSTEM})
    return out, tools


def _one(block: str) -> Optional[str]:
    try:
        obj = json.loads(block)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not obj["name"]:
        return None
    args = obj.get("arguments", {})
    if isinstance(args, str):            # some models put the arguments in as a JSON string
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict) or set(obj) - {"name", "arguments"}:
        return None
    return TC.format_call(obj["name"], args)


def from_reply(text: str) -> str:
    """The open model's reply in the SHNU format. One well-formed call -> the SHNU call text; more than one
    call, or one that does not parse -> a call opener the judge counts as a miss ("unparsed"); <handoff/>
    alone -> ``TC.HANDOFF``; anything else -> the plain text."""
    t = text.strip()
    if t == TC.HANDOFF:
        return TC.HANDOFF
    if TC.OPEN not in t:
        return t
    blocks = _BLOCK.findall(t)
    if len(blocks) == 1 and t.startswith(TC.OPEN):
        call = _one(blocks[0])
        if call is not None:
            return call
    if not blocks:                        # opened but never closed within the token budget
        return TC.OPEN + t.split(TC.OPEN, 1)[1]
    return TC.OPEN + " " + t              # several calls or text around one: a call the judge rejects


def train_example(tok, messages: Sequence[Dict], max_len: int) -> Optional[Dict]:
    """{"inp", "lab"} for one SHNU training conversation in the open model's chat template: every assistant
    turn (its text, or its call rendered by the template, through the end-of-turn token) is a target, the rest
    is context (-100). Segments are tokenised one by one at the template's turn boundaries, so a target starts
    exactly where generation starts at inference. None if the template is not prefix-stable or the
    conversation is longer than ``max_len``."""
    chat, tools = to_chat(messages)
    ids: List[int] = []
    lab: List[int] = []
    done = ""
    for k, m in enumerate(chat):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(chat[:k], tools=tools, tokenize=False, add_generation_prompt=True)
        upto = tok.apply_chat_template(chat[:k + 1], tools=tools, tokenize=False)
        if not prefix.startswith(done) or not upto.startswith(prefix):
            return None
        ctx = tok(prefix[len(done):], add_special_tokens=False)["input_ids"]
        tgt = tok(upto[len(prefix):], add_special_tokens=False)["input_ids"]
        ids += ctx + tgt
        lab += [-100] * len(ctx) + tgt
        done = upto
    if not tgt_any(lab) or len(ids) > max_len:
        return None
    return {"inp": ids, "lab": lab}


def tgt_any(lab: Sequence[int]) -> bool:
    return any(t != -100 for t in lab)
