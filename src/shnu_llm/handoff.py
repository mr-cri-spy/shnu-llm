"""EXP-022 data helpers: a second tool-call source (ToolACE), hand-off examples and longer tool lists.

Pure Python (no torch), so every rule here is tested on CPU.

- ToolACE (Team-ACE/ToolACE, Apache-2.0) writes calls as Python, ``[get_x(a="b", n=2)]``, after a
  system turn that lists the tools as JSON. ``toolace_conversation`` rewrites a row into SHNU messages in
  the one EXP-016 format (``shnu_llm.toolcall``). A turn with several calls at once, or one that does not
  parse, ends the conversation just before it (the kept prefix must still end with an assistant turn).
- ``handoff_example``: a request whose tool has been removed from the list, answered with the hand-off
  tag (``toolcall.HANDOFF``), so the model learns to pass on requests no listed tool can serve.
- ``distractor_example``: the same request with extra unrelated tools in the list and the original call
  as the answer, so the model learns to pick from longer lists.
- ``leak_names`` / ``norm_name``: training rows whose tools share a name with a BFCL test function are
  dropped, so the BFCL numbers measure transfer, not memory.

Every random choice comes from ``rng_for(key)``, seeded by a hash of the example id, so the data is
identical on every rebuild.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import toolcall as TC

TOOLACE_LIST_HEAD = "Here is a list of functions in JSON format that you can invoke:"
_TYPE_MAP = {"dict": "object", "float": "number", "int": "integer", "bool": "boolean", "list": "array",
             "tuple": "array", "any": "string", "str": "string"}
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def rng_for(key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"))


def norm_name(name: str) -> str:
    """Name used for the BFCL leakage check: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def normalize_schema(s):
    """Python-style type names (dict, int, float, ...) -> the JSON-schema names glaive uses."""
    if isinstance(s, dict):
        return {k: (_TYPE_MAP.get(v, v) if k == "type" and isinstance(v, str) else normalize_schema(v))
                for k, v in s.items()}
    if isinstance(s, list):
        return [normalize_schema(x) for x in s]
    return s


def normalize_tool(t: Dict) -> Optional[Dict]:
    if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"].strip():
        return None
    out = {"name": t["name"], "description": t.get("description") or ""}
    params = t.get("parameters")
    out["parameters"] = normalize_schema(params) if isinstance(params, dict) else {"type": "object", "properties": {}}
    return out


# ---------------------------------------------------------------- ToolACE
def toolace_tools(system: str) -> Optional[List[Dict]]:
    i = (system or "").find(TOOLACE_LIST_HEAD)
    if i < 0:
        return None
    j = system.find("[", i + len(TOOLACE_LIST_HEAD))
    if j < 0:
        return None
    try:
        raw, _ = json.JSONDecoder().raw_decode(system, j)
    except ValueError:
        return None
    if not isinstance(raw, list) or not raw:
        return None
    tools = [normalize_tool(t) for t in raw]
    if any(t is None for t in tools) or len({t["name"] for t in tools}) != len(tools):
        return None
    return tools


def _close_paren(s: str, start: int) -> int:
    """Index of the ')' closing the '(' at ``start - 1``, skipping brackets inside string literals."""
    depth, quote, k = 1, None, start
    while k < len(s):
        ch = s[k]
        if quote:
            if ch == "\\":
                k += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return k
        k += 1
    return -1


def _literal(node):
    """Python literal -> JSON value. Names true/false/null/None are accepted as their values."""
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null", "None", "True", "False"):
        return {"true": True, "True": True, "false": False, "False": False}.get(node.id)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise ValueError("dict unpacking")
        out = {}
        for k, v in zip(node.keys, node.values):
            key = _literal(k)
            if not isinstance(key, str):
                raise ValueError("non-string key")
            out[key] = _literal(v)
        return out
    v = ast.literal_eval(node)
    if isinstance(v, (set, bytes, complex)):
        raise ValueError("not a JSON value")
    return v


def parse_toolace_calls(text: str, names: Sequence[str]) -> Optional[List[Dict]]:
    """``[f(a=1), g(b="x")]`` -> [{"name", "arguments"}, ...] using the listed tool names (they may contain
    spaces, so the name is matched against the list, longest first). None if anything does not parse."""
    t = (text or "").strip()
    if not (t.startswith("[") and t.endswith("]")):
        return None
    body, calls = t[1:-1].strip(), []
    order = sorted(set(names), key=len, reverse=True)
    while body:
        name = next((n for n in order if body.startswith(n + "(")), None)
        if name is None:
            return None
        end = _close_paren(body, len(name) + 1)
        if end < 0:
            return None
        inner = body[len(name) + 1:end]
        try:
            node = ast.parse(f"f({inner})", mode="eval").body
        except SyntaxError:
            return None
        if node.args or any(k.arg is None for k in node.keywords):
            return None
        try:
            args = {k.arg: _literal(k.value) for k in node.keywords}
        except (ValueError, SyntaxError, TypeError):
            return None
        calls.append({"name": name, "arguments": args})
        body = body[end + 1:].lstrip()
        if body.startswith(","):
            body = body[1:].lstrip()
        elif body:
            return None
    return calls or None


def is_english(text: str) -> bool:
    return not _CJK.search(text or "")


def toolace_conversation(row: Dict, detail: bool = False) -> Tuple[Optional[List[Dict]], str]:
    """(messages, status). status: "ok", "cut" (ended before a multi-call or unparsed turn), or a drop
    reason ("no_tools", "not_english", "bad_role", "empty", "nothing_kept"). With ``detail`` (EXP-023),
    "nothing_kept" after a first answer that was a call is split into "first_multi" (several calls in one
    turn, dropped by design) and "first_unparsed" (a call the rewrite could not read)."""
    tools = toolace_tools(row.get("system", ""))
    if not tools:
        return None, "no_tools"
    conv = row.get("conversations") or []
    if not all(is_english(c.get("value", "")) for c in conv):
        return None, "not_english"
    names = [t["name"] for t in tools]
    msgs = [{"role": "system", "content": TC.system_prompt(tools)}]
    status, why = "ok", None
    for c in conv:
        role, body = c.get("from"), (c.get("value") or "").strip()
        if role not in ("user", "assistant", "tool"):
            return None, "bad_role"
        if not body:
            return None, "empty"
        if role == "assistant" and body.startswith("[") and body.endswith("]"):
            calls = parse_toolace_calls(body, names)
            if calls is None or len(calls) != 1:
                status, why = "cut", ("first_unparsed" if calls is None else "first_multi")
                break
            body = TC.format_call(calls[0]["name"], calls[0]["arguments"])
        elif role == "tool":
            try:
                body = TC.dumps(json.loads(body))
            except ValueError:
                pass
        msgs.append({"role": role, "content": body})
    while len(msgs) > 1 and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len(msgs) < 3:
        return None, (why if detail and why else "nothing_kept")
    return msgs, status


# ---------------------------------------------------------------- augmentation
def first_call_case(messages: Sequence[Dict]) -> Optional[Tuple[List[Dict], Dict, List[Dict]]]:
    """(prompt messages without the system turn, the call, tools) at the first assistant turn if it is a
    call to a listed tool; None otherwise."""
    if not messages or messages[0]["role"] != "system":
        return None
    tools = TC.tools_from_system(messages[0]["content"]) or []
    for k, m in enumerate(messages):
        if m["role"] == "assistant":
            call = TC.parse_call(m["content"])
            if call is None or call["name"] not in {t.get("name") for t in tools}:
                return None
            return [dict(x) for x in messages[1:k]], call, tools
    return None


def tool_pool(conversations: Iterable[Dict], banned: Set[str] = frozenset()) -> List[Dict]:
    """Distinct tools (by name) from the system turns of ``conversations``, minus BFCL-leaking names,
    sorted by name so the pool is the same on every build."""
    seen: Dict[str, Dict] = {}
    for c in conversations:
        msgs = c["messages"]
        if msgs and msgs[0]["role"] == "system":
            for t in TC.tools_from_system(msgs[0]["content"]) or []:
                n = t.get("name")
                if isinstance(n, str) and n not in seen and norm_name(n) not in banned:
                    seen[n] = t
    return [seen[n] for n in sorted(seen)]


def _draw(pool: Sequence[Dict], k: int, avoid: Set[str], rng: random.Random) -> List[Dict]:
    out, tries = [], 0
    while len(out) < k and tries < 20 * k + 20:
        t = pool[rng.randrange(len(pool))]
        tries += 1
        if norm_name(t["name"]) not in avoid:
            out.append(t)
            avoid = avoid | {norm_name(t["name"])}
    return out


_NAME_STOP = {"get", "set", "fetch", "find", "check", "calculate", "calc", "create", "search", "list", "update",
              "delete", "generate", "convert", "retrieve", "add", "make", "compute", "the", "a", "an", "to", "of",
              "by", "for", "and", "info", "information", "data", "details", "api", "v1", "v2"}
_WORD_STOP = {"the", "a", "an", "to", "of", "for", "and", "or", "in", "on", "by", "with", "is", "are", "be", "this",
              "that", "it", "as", "at", "from", "can", "you", "me", "my", "i", "please", "what", "how", "get",
              "given", "specified", "based", "using", "which", "will", "would", "need", "want", "like", "some"}


def _name_tokens(name: str) -> Set[str]:
    parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower()
    return {w for w in re.split(r"[^a-z0-9]+", parts) if w and w not in _NAME_STOP}


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", (text or "").lower()) if w not in _WORD_STOP}


class NearPool:
    """EXP-034: hand-off fills that look like BFCL's irrelevance cases, one tool on a nearby topic that cannot
    serve the request. A candidate shares no name word with the removed tool (so it is not a renamed copy of
    it) and is ranked by how many words its name and description share with the request and the removed tool."""

    def __init__(self, pool: Sequence[Dict]):
        self.pool = list(pool)
        self.names = [_name_tokens(t["name"]) for t in self.pool]
        self.index: Dict[str, List[int]] = {}
        for i, t in enumerate(self.pool):
            for w in _words(t.get("description", "")) | self.names[i]:
                self.index.setdefault(w, []).append(i)

    def draw(self, call_tool: Dict, request: str, avoid: Set[str], rng: random.Random, top: int = 8) -> List[Dict]:
        own = _name_tokens(call_tool.get("name", ""))
        want = _words(request) | _words(call_tool.get("description", "")) | own
        score: Dict[int, int] = {}
        for w in want:
            for i in self.index.get(w, ()):
                score[i] = score.get(i, 0) + 1
        ok = [i for i, sc in score.items() if sc >= 2 and not (self.names[i] & own)
              and norm_name(self.pool[i]["name"]) not in avoid]
        if not ok:
            return []
        ok.sort(key=lambda i: (-score[i], self.pool[i]["name"]))
        return [self.pool[rng.choice(ok[:top])]]


def handoff_example(conv: Dict, pool: Sequence[Dict], max_fill: int = 3, near: "NearPool" = None) -> Optional[Dict]:
    """Remove the called tool from the list; the answer becomes the hand-off tag. If no tool is left,
    1..max_fill unrelated tools from ``pool`` take its place, or (``near``, EXP-034) one tool on a nearby topic,
    falling back to the random fill when none qualifies. None if the first turn is not a call."""
    case = first_call_case(conv["messages"])
    if case is None or not pool:
        return None
    prompt, call, tools = case
    rng = rng_for("handoff:" + conv["id"])
    keep = [t for t in tools if t.get("name") != call["name"]]
    fill = None
    if not keep and near is not None:
        called = next((t for t in tools if t.get("name") == call["name"]), {"name": call["name"]})
        request = " ".join(m["content"] for m in prompt if m["role"] == "user")
        keep = near.draw(called, request, {norm_name(call["name"])}, rng)
        fill = "near" if keep else "random"
    if not keep:
        keep = _draw(pool, rng.randint(1, max_fill), {norm_name(call["name"])}, rng)
        if not keep:
            return None
    msgs = [{"role": "system", "content": TC.system_prompt(keep)}] + prompt + \
           [{"role": "assistant", "content": TC.HANDOFF}]
    out = {"id": conv["id"] + ":handoff", "source": conv["source"] + "_handoff", "messages": msgs,
           "tool_call": False, "removed": call["name"]}
    if fill:
        out["fill"] = fill
    return out


def distractor_example(conv: Dict, pool: Sequence[Dict], lo: int = 2, hi: int = 6) -> Optional[Dict]:
    """Add lo..hi unrelated tools at random places in the list; the answer stays the original call."""
    case = first_call_case(conv["messages"])
    if case is None or not pool:
        return None
    prompt, call, tools = case
    rng = rng_for("distract:" + conv["id"])
    extra = _draw(pool, rng.randint(lo, hi), {norm_name(t.get("name", "")) for t in tools}, rng)
    if not extra:
        return None
    full = list(tools)
    for t in extra:
        full.insert(rng.randint(0, len(full)), t)
    msgs = [{"role": "system", "content": TC.system_prompt(full)}] + prompt + \
           [{"role": "assistant", "content": TC.format_call(call["name"], call["arguments"])}]
    return {"id": conv["id"] + ":distract", "source": conv["source"] + "_distract", "messages": msgs,
            "tool_call": True, "n_tools": len(full)}


# ---------------------------------------------------------------- BFCL leakage
def leak_names(bfcl_rows: Iterable[Dict]) -> Set[str]:
    return {norm_name(f["name"]) for r in bfcl_rows for f in r.get("function", []) if isinstance(f.get("name"), str)}


def leak_questions(bfcl_rows: Iterable[Dict]) -> Set[str]:
    out = set()
    for r in bfcl_rows:
        for turn in r.get("question") or []:
            for m in turn:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    out.add(" ".join(m["content"].lower().split()))
    return out


def leaks(conv: Dict, names: Set[str], questions: Set[str]) -> bool:
    msgs = conv["messages"]
    if msgs and msgs[0]["role"] == "system":
        for t in TC.tools_from_system(msgs[0]["content"]) or []:
            if norm_name(str(t.get("name", ""))) in names:
                return True
    return any(m["role"] == "user" and " ".join(m["content"].lower().split()) in questions for m in msgs)


# ---------------------------------------------------------------- APIGen (EXP-028)
def _apigen_type(t) -> str:
    """xLAM's Python-style type strings ("str, optional", "List[int]", "Dict[str, Any]") -> JSON-schema names."""
    base = str(t or "").split(",")[0].strip().lower()
    base = base.split("[")[0].strip()
    if base in ("list", "tuple", "set", "array", "sequence"):
        return "array"
    if base in ("dict", "object", "mapping"):
        return "object"
    return _TYPE_MAP.get(base, {"string": "string", "integer": "integer", "number": "number",
                                "boolean": "boolean"}.get(base, "string"))


def apigen_tools(raw: str) -> Optional[List[Dict]]:
    """argilla/apigen-function-calling ``tools`` (a JSON string) -> SHNU tools. Two shapes: xLAM's flat
    ``{"name", "description", "parameters": {p: {"description", "type", "default"}}}`` (a parameter is
    required unless its type says "optional"), and OpenAI-style ``{"type": "function", "function": {...}}``
    with a JSON-schema ``parameters`` (distilabel rows)."""
    try:
        items = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return None
    if not isinstance(items, list) or not items:
        return None
    out = []
    for it in items:
        if not isinstance(it, dict):
            return None
        if isinstance(it.get("function"), dict):
            t = normalize_tool(it["function"])
        else:
            params = it.get("parameters") if isinstance(it.get("parameters"), dict) else {}
            if params.get("type") == "object" and isinstance(params.get("properties"), dict):
                t = normalize_tool(it)
            else:
                props, req = {}, []
                for p, spec in params.items():
                    spec = spec if isinstance(spec, dict) else {}
                    props[p] = {"type": _apigen_type(spec.get("type")), "description": spec.get("description") or ""}
                    if "optional" not in str(spec.get("type", "")).lower():
                        req.append(p)
                t = normalize_tool({"name": it.get("name"), "description": it.get("description"),
                                    "parameters": {"type": "object", "properties": props, "required": req}})
        if t is None:
            return None
        out.append(t)
    if len({t["name"] for t in out}) != len(out):
        return None
    return out


def apigen_conversation(row: Dict) -> Tuple[Optional[List[Dict]], str]:
    """(messages, status) for one APIGen row: system (listed tools), user (query), assistant (the call).
    Only single-call answers to a listed tool are kept; status names the drop reason otherwise."""
    tools = apigen_tools(row.get("tools"))
    if not tools:
        return None, "no_tools"
    query = (row.get("query") or "").strip()
    if not query:
        return None, "empty"
    if not is_english(query):
        return None, "not_english"
    ans = (row.get("answers") or "").strip()
    if not ans.startswith("["):
        return None, "not_a_call"
    try:
        calls = json.loads(ans)
    except ValueError:
        return None, "unparsed"
    if not isinstance(calls, list) or len(calls) != 1:
        return None, "multi_call" if isinstance(calls, list) and calls else "unparsed"
    c = calls[0]
    if not isinstance(c, dict) or c.get("name") not in {t["name"] for t in tools} \
            or not isinstance(c.get("arguments", {}), dict):
        return None, "unknown_tool"
    return ([{"role": "system", "content": TC.system_prompt(tools)}, {"role": "user", "content": query},
             {"role": "assistant", "content": TC.format_call(c["name"], c.get("arguments") or {})}], "ok")
