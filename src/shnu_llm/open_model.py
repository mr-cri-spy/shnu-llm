"""EXP-031: score an open chat model (Qwen2.5-0.5B-Instruct) with the SHNU gate eval.

The SHNU cases and judge use one call format (``shnu_llm.toolcall``): a system turn that starts with
``SYSTEM_HEAD`` and lists the tools as JSON, and a call reply ``<tool_call>{"name", "arguments"}</tool_call>``.
``to_chat`` turns a SHNU case into the open model's own chat messages and tool list (for
``tokenizer.apply_chat_template(..., tools=...)``); ``from_reply`` turns its reply back into the SHNU format so
the same judge scores it. Nothing here needs transformers or a GPU.
"""
from __future__ import annotations

import os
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


class ToolCaller:
    """The tool-call model behind SHNU's /chat (Kiran, 2026-12-28): it only decides and writes calls. Its reply,
    in the SHNU format, is used only when it is a call or ``<handoff/>``; any plain text it writes is dropped,
    and SHNU writes the words the user sees. ``model`` / ``tok``: a transformers causal LM and its tokenizer
    (e.g. Qwen2.5-0.5B-Instruct with the EXP-032 adapter merged)."""

    def __init__(self, model, tok, device: str = "cpu", max_new: int = 160, label: str = "tool-caller",
                 promise_guard: bool = True):
        self.model, self.tok, self.device, self.max_new, self.label = model, tok, device, max_new, label
        self.promise_guard = promise_guard   # EXP-035 guard: a promise with no call is decoded again as a call

    def prompt_len(self, messages: Sequence[Dict]) -> int:
        chat, tools = to_chat(messages)
        p = self.tok.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True)
        return len(self.tok(p, add_special_tokens=False)["input_ids"])

    def _generate(self, prompt: str, stop_fn=None) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                return bool(stop_fn and stop_fn())

        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with torch.no_grad():
            # repetition_penalty=1.0 on purpose: Qwen's generation_config.json sets 1.1, which the gate eval
            # (scripts/run_exp031.py) overrides; left at 1.1 it cost 6 of 40 held-out glaive calls on /chat.
            gen = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False, temperature=None,
                                      top_p=None, top_k=None, repetition_penalty=1.0,
                                      pad_token_id=self.tok.pad_token_id,
                                      eos_token_id=self.tok.eos_token_id,
                                      stopping_criteria=StoppingCriteriaList([_Stop()]))
        new = gen[0, enc["input_ids"].shape[1]:].tolist()
        eos = self.tok.eos_token_id
        if eos in new:
            new = new[:new.index(eos)]
        return self.tok.decode(new, skip_special_tokens=True)

    def decide(self, messages: Sequence[Dict], stop_fn=None) -> str:
        """``messages`` as SHNU renders them (tool list in the first system turn). Greedy; ``stop_fn`` (no
        arguments, True to stop) ends decoding early, which leaves an unclosed call (not a call).
        Promise guard: a reply that only promises to act ("Sure, let me calculate that for you.") while tools
        are listed is decoded again with "<tool_call>" forced first (EXP-035 held-out calls 0.771 -> 0.893,
        BFCL irrelevance and precision unchanged; scripts/guard_eval.py on the exp036 branch)."""
        from .promise import is_promise

        chat, tools = to_chat(messages)
        p = self.tok.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True)
        reply = from_reply(self._generate(p, stop_fn))
        if (self.promise_guard and tools and not TC.is_call(reply) and not TC.is_handoff(reply)
                and is_promise(reply) and not (stop_fn and stop_fn())):
            reply = from_reply("<tool_call>" + self._generate(p + "<tool_call>", stop_fn))
        return reply


def load_tool_caller(base: str, revision: Optional[str] = None, adapter: Optional[str] = None,
                     device: str = "cpu", label: Optional[str] = None, max_new: int = 160) -> "ToolCaller":
    """Load the tool-call model for ``/chat``. ``base``: a local folder or a Hugging Face repo id (pin
    ``revision``); ``adapter``: optional LoRA file from scripts/run_exp032.py (``{"lora", "config", "base"}``),
    applied and merged into the base. The adapter is read with ``weights_only=True`` and must match the base's
    layers exactly; a base name recorded in the adapter that differs from ``base`` is refused."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import lora as LO

    tok = AutoTokenizer.from_pretrained(base, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=torch.float32)
    name = label or base
    if adapter:
        ad = torch.load(adapter, map_location="cpu", weights_only=True)
        if not isinstance(ad, dict) or not {"lora", "config"} <= set(ad):
            raise ValueError(f"{adapter}: not a LoRA adapter file (needs 'lora' and 'config')")
        if ad.get("base") and ad["base"] != base and os.path.basename(base.rstrip("/")) != ad["base"].split("/")[-1]:
            raise ValueError(f"{adapter} was trained on {ad['base']!r}, not {base!r}")
        c = ad["config"]
        LO.apply_lora(model, c["target_modules"], c["r"], c["alpha"], 0.0)
        own = {n: p for n, p in model.named_parameters() if n.endswith("lora_A") or n.endswith("lora_B")}
        if set(own) != set(ad["lora"]):
            raise ValueError(f"{adapter}: adapter layers do not match the base model "
                             f"({len(set(own) ^ set(ad['lora']))} differ)")
        with torch.no_grad():
            for n, p in own.items():
                t = ad["lora"][n]
                if tuple(t.shape) != tuple(p.shape):
                    raise ValueError(f"{adapter}: {n} has shape {tuple(t.shape)}, expected {tuple(p.shape)}")
                p.copy_(t.to(p.dtype))
        model = LO.merge_lora(model)
        name = label or f"{base} + {os.path.basename(adapter)}"
    model = model.to(device).eval()
    if device.startswith("cuda"):
        model = model.half()
    return ToolCaller(model, tok, device=device, max_new=max_new, label=name)
