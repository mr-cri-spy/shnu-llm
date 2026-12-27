"""Schema-guided tool-call decoding (EXP-025).

When a reply opens a tool call, the call is decoded again against the tool list in the system turn:

- the tool name is chosen from the listed names (highest model log-probability of the whole reply);
- argument keys are chosen from that tool's parameters that are not used yet; the object may close only
  once every required parameter is present (and must close when none is left);
- each value follows its declared type: ``enum`` and ``boolean`` values are chosen from their options,
  ``integer`` / ``number`` values are decoded with only number tokens allowed, strings are decoded freely
  inside a forced opening quote until the closing quote, anything else is decoded freely until one JSON
  value is complete.

Every choice is the model's own (argmax or the highest log-probability option); only structure the schema
already fixes is forced. The reply text is re-tokenised whenever forced text is added, so the model always
sees the canonical tokenisation. The whole reply keeps the same token budget as free decoding; a call that
runs out of budget is returned unclosed, as free decoding would.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence

from . import toolcall as TC

NAME_HEAD = TC.OPEN + '{"name": "'
ARGS_HEAD = '", "arguments": {'
CLOSE_TAIL = "}}" + TC.CLOSE
_NUM_CHARS = set("0123456789-+.eE")
_INT_CHARS = set("0123456789-")
_NUM_RE = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?")
_INT_RE = re.compile(r"-?(0|[1-9]\d*)")
_EDGE = " \t\n.,;:!?\"'()[]{}<>"


def copy_spans(text: str, max_words: int = 8, limit: int = 400) -> List[str]:
    """Contiguous word spans of ``text`` (1..max_words words, punctuation trimmed at both ends), in order of
    first appearance, without duplicates; at most ``limit`` (EXP-026 copy candidates for string values)."""
    words = (text or "").split()
    out, seen = [], set()
    for n in range(1, max_words + 1):
        for i in range(len(words) - n + 1):
            span = " ".join(words[i:i + n]).strip(_EDGE)
            if span and span not in seen:
                seen.add(span)
                out.append(span)
                if len(out) >= limit:
                    return out
    return out


def _esc(s: str) -> str:
    return json.dumps(s, ensure_ascii=False)[1:-1]


def schema_of(tool: Dict) -> Dict:
    """(properties, required) of a listed tool, tolerant of the shapes glaive, ToolACE and BFCL use."""
    p = tool.get("parameters") or {}
    props = p.get("properties") if isinstance(p, dict) else None
    props = props if isinstance(props, dict) else {}
    req = p.get("required") if isinstance(p, dict) else None
    req = [r for r in (req if isinstance(req, list) else []) if r in props]
    return {"properties": props, "required": req}


def value_end(text: str) -> Optional[int]:
    """Index just past one complete JSON value at the start of ``text`` (leading spaces allowed), None if the
    value is not complete yet, -1 if ``text`` cannot start a JSON value. A number is complete only once a
    character that cannot continue it follows."""
    i = len(text) - len(text.lstrip())
    if i == len(text):
        return None
    c = text[i]
    if c == '"':
        k = i + 1
        while k < len(text):
            if text[k] == "\\":
                k += 2
                continue
            if text[k] == '"':
                return k + 1
            k += 1
        return None
    if c in "[{":
        depth, k, quote = 0, i, False
        while k < len(text):
            ch = text[k]
            if quote:
                if ch == "\\":
                    k += 2
                    continue
                if ch == '"':
                    quote = False
            elif ch == '"':
                quote = True
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    try:
                        json.loads(text[i:k + 1])
                    except ValueError:
                        return -1
                    return k + 1
            k += 1
        return None
    for lit in ("true", "false", "null"):
        if text.startswith(lit, i):
            return i + len(lit)
        if lit.startswith(text[i:]):
            return None
    if c in "-0123456789":
        k = i
        while k < len(text) and text[k] in _NUM_CHARS:
            k += 1
        if k == len(text):
            return None
        m = _NUM_RE.fullmatch(text[i:k])
        return k if m else -1
    return -1


class _Vocab:
    """Token ids grouped by what their decoded text can do inside a number (built once per tokenizer)."""

    def __init__(self, tok):
        self.num, self.int, self.stop = [], [], []
        for t in range(tok.get_vocab_size()):
            s = tok.decode([t])
            if not s:
                continue
            core = s.lstrip(" ")
            if core and set(core) <= _NUM_CHARS:
                self.num.append(t)
                if set(core) <= _INT_CHARS:
                    self.int.append(t)
            elif s.lstrip()[:1] in (",", "}") and s.strip():
                self.stop.append(t)


_VOCABS: Dict[int, _Vocab] = {}


def _vocab(tok) -> _Vocab:
    v = _VOCABS.get(id(tok))
    if v is None:
        v = _VOCABS[id(tok)] = _Vocab(tok)
    return v


class GuidedDecoder:
    def __init__(self, model, tok, device: str, max_new: int, batch: int = 8, stop_fn=None,
                 copy_values: bool = False, name_mean: bool = False, prefix_cache: bool = False):
        self.model, self.tok, self.device, self.max_new, self.batch = model, tok, device, max_new, batch
        self.copy_values = copy_values  # EXP-026: string values may also be copied from the user's request
        self.name_mean = name_mean      # EXP-027: the tool name is chosen by mean, not summed, log-probability
        self.prefix_cache = prefix_cache  # score candidates on one cached pass over their shared prefix (same scores)
        self.copy_from = ""
        self.stop_fn = stop_fn          # e.g. a server deadline: when it returns True, decoding stops (unclosed)
        self.block = model.cfg.block_size
        self.pad = tok.token_to_id("<pad>") or 0

    def _stopped(self) -> bool:
        return bool(self.stop_fn is not None and self.stop_fn())

    # ------------------------------------------------------------ model access
    def _ids(self, prompt: Sequence[int], text: str) -> List[int]:
        return list(prompt) + self.tok.encode(text).ids

    def _over(self, prompt, text) -> bool:
        return len(self.tok.encode(text).ids) > self.max_new

    def _logits_last(self, ids: List[int]):
        import torch
        x = torch.tensor([ids[-self.block:]], device=self.device)
        return self.model(x)[0][0, -1].float()

    def _score(self, prompt: Sequence[int], texts: Sequence[str], tail=None) -> List[float]:
        """Sum of log-probabilities of each candidate reply's tokens (the prompt is shared). With ``tail`` (one
        token count per text), the mean log-probability of each text's last ``tail[i]`` tokens instead."""
        import torch
        if self.prefix_cache:
            fast = self._score_cached(prompt, texts, tail)
            if fast is not None:
                return fast
        out = []
        for b in range(0, len(texts), self.batch):
            full = [self._ids(prompt, t) for t in texts[b:b + self.batch]]
            n_reply = [len(f) - len(prompt) for f in full]
            seqs = [f[-(self.block + 1):] for f in full]
            L = max(len(s) for s in seqs)
            x = torch.full((len(seqs), L - 1), self.pad, dtype=torch.long, device=self.device)
            for r, s in enumerate(seqs):
                x[r, :len(s) - 1] = torch.tensor(s[:-1], device=self.device)
            lp = torch.log_softmax(self.model(x)[0].float(), -1)
            for r, s in enumerate(seqs):
                start = max(1, len(s) - n_reply[r])
                tgt = torch.tensor(s[start:], device=self.device)
                tok_lp = lp[r, start - 1:len(s) - 1].gather(1, tgt[:, None])[:, 0]
                if tail is None:
                    out.append(float(tok_lp.sum()))
                else:
                    k = max(1, min(int(tail[b + r]), tok_lp.numel()))
                    out.append(float(tok_lp[-k:].mean()))
        return out

    def _score_cached(self, prompt: Sequence[int], texts: Sequence[str], tail=None):
        """``_score`` with the shared prefix run once (KV cache) and only each candidate's own tokens run per batch.
        Returns None (caller falls back) when a sequence would not fit the context without truncation."""
        import torch
        full = [self._ids(prompt, t) for t in texts]
        if not full or max(len(f) for f in full) > self.block:
            return None
        lcp = len(prompt)                                  # every candidate shares the prompt; replies differ after it
        if lcp < 1 or min(len(f) for f in full) <= lcp:
            return None
        logits, _, past = self.model(torch.tensor([full[0][:lcp]], device=self.device), use_cache=True)
        first_lp = torch.log_softmax(logits[0, -1].float(), -1)
        out = []
        for b in range(0, len(full), self.batch):
            chunk = full[b:b + self.batch]
            suf = [f[lcp:] for f in chunk]
            L = max(len(x) for x in suf)
            x = torch.full((len(suf), L), self.pad, dtype=torch.long, device=self.device)
            for r, sq in enumerate(suf):
                x[r, :len(sq)] = torch.tensor(sq, device=self.device)
            pk = [(k.expand(len(suf), -1, -1, -1), v.expand(len(suf), -1, -1, -1)) for k, v in past]
            lg = self.model(x, past_kv=pk, use_cache=True)[0].float()
            lp = torch.log_softmax(lg, -1)
            for r, f in enumerate(chunk):
                n_reply = len(f) - len(prompt)
                start = len(f) - n_reply                      # first reply position in f (>= 1 as in _score)
                vals = []
                for pos in range(max(1, start), len(f)):     # predict f[pos] from position pos-1
                    src = pos - 1
                    vals.append(first_lp[f[pos]] if src == lcp - 1 else lp[r, src - lcp, f[pos]])
                tok_lp = torch.stack(vals) if vals else torch.zeros(0)
                if tail is None:
                    out.append(float(tok_lp.sum()))
                else:
                    k = max(1, min(int(tail[b + r]), tok_lp.numel()))
                    out.append(float(tok_lp[-k:].mean()))
        return out

    def _choose(self, prompt, text: str, options: Sequence[str], mean: bool = False) -> str:
        """The option the model scores highest after ``text``: summed log-probability, or with ``mean`` the mean
        over the option's own tokens (EXP-027: removes the preference for short options)."""
        if len(options) == 1:
            return options[0]
        tail = None
        if mean:
            base = len(self.tok.encode(text).ids)
            tail = [max(1, len(self.tok.encode(text + o).ids) - base) for o in options]
        sc = self._score(prompt, [text + o for o in options], tail=tail)
        return options[max(range(len(options)), key=lambda i: sc[i])]

    def _free(self, prompt, text: str, allow=None, stop_ids=None):
        """Greedy tokens after ``text`` until a JSON value is complete (``value_end``); returns the new text
        (just the value) or None when the budget ran out or the value cannot be JSON."""
        ids = self._ids(prompt, text)
        n_reply = len(ids) - len(prompt)
        gen: List[int] = []
        past = None                                   # prefix_cache: the context is run once, then one token a step
        use_cache = self.prefix_cache and len(ids) + self.max_new - n_reply <= self.block
        while n_reply + len(gen) < self.max_new:
            if self._stopped():
                return None
            if use_cache:
                import torch
                step = ids if past is None else gen[-1:]
                out = self.model(torch.tensor([step], device=self.device), past_kv=past, use_cache=True)
                lg, past = out[0][0, -1].float(), out[2]
            else:
                lg = self._logits_last(ids + gen)
            if allow is not None:
                keep = list(allow) + (list(stop_ids) if gen and stop_ids else [])
                mask = lg.new_full(lg.shape, float("-inf"))
                mask[keep] = 0.0
                lg = lg + mask
            gen.append(int(lg.argmax()))
            s = self.tok.decode(gen)
            e = value_end(s)
            if e is None:
                continue
            if e < 0:
                return None
            return s[:e]
        return None

    # ------------------------------------------------------------ one call
    def _value(self, prompt, text: str, spec: Dict) -> Optional[str]:
        spec = spec if isinstance(spec, dict) else {}
        enum = spec.get("enum")
        if isinstance(enum, list) and enum and all(isinstance(e, (str, int, float, bool)) for e in enum):
            return self._choose(prompt, text, [" " + json.dumps(e, ensure_ascii=False) for e in enum])
        t = spec.get("type")
        if t == "boolean":
            return self._choose(prompt, text, [" true", " false"])
        if t in ("integer", "number"):
            v = _vocab(self.tok)
            got = self._free(prompt, text, allow=v.int if t == "integer" else v.num, stop_ids=v.stop)
            if got is None:
                return None
            ok = (_INT_RE if t == "integer" else _NUM_RE).fullmatch(got.strip())
            return got if ok else None
        if t == "string":
            rest = self._free_string(prompt, text + ' "')
            free = None if rest is None else ' "' + rest
            if not (self.copy_values and self.copy_from):
                return free
            # EXP-026: the free value competes with spans copied from the request; the model's own
            # probability of the whole value (closing quote included) picks one
            opts = [free] if free is not None else []
            for sp in copy_spans(self.copy_from):
                o = " " + json.dumps(sp, ensure_ascii=False)
                if o not in opts and not self._over(prompt, text + o):
                    opts.append(o)
            return self._choose(prompt, text, opts) if opts else None
        return self._free(prompt, text)

    def _free_string(self, prompt, text: str) -> Optional[str]:
        """Greedy tokens inside a string whose opening quote is in ``text``, up to and including the closing
        quote; None when the budget ran out."""
        ids = self._ids(prompt, text)
        n_reply = len(ids) - len(prompt)
        gen: List[int] = []
        while n_reply + len(gen) < self.max_new:
            if self._stopped():
                return None
            gen.append(int(self._logits_last(ids + gen).argmax()))
            e = value_end('"' + self.tok.decode(gen))
            if e is not None and e > 0:
                return ('"' + self.tok.decode(gen))[1:e]
        return None

    def call(self, prompt: Sequence[int], tools: Sequence[Dict], copy_from: str = "") -> str:
        """The call as text. ``copy_from`` (the user's request) is used only when ``copy_values`` is on."""
        self.copy_from = copy_from or ""
        names = [t["name"] for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str) and t["name"]]
        if not names:
            return ""
        text = NAME_HEAD
        name = self._choose(prompt, text, [_esc(n) + '"' for n in names], mean=self.name_mean)[:-1]
        tool = tools[[_esc(n) for n in names].index(name)]
        sch = schema_of(tool)
        props, req = sch["properties"], sch["required"]
        text += name + ARGS_HEAD
        used: List[str] = []
        while True:
            if self._over(prompt, text) or self._stopped():
                return text
            left = [k for k in props if k not in used]
            sep = ", " if used else ""
            opts = [sep + json.dumps(k, ensure_ascii=False) + ":" for k in left]
            if all(r in used for r in req):
                opts.append(CLOSE_TAIL)
            if not opts:
                opts = [CLOSE_TAIL]
            pick = self._choose(prompt, text, opts)
            text += pick
            if pick == CLOSE_TAIL:
                return text
            key = left[opts.index(pick)]
            used.append(key)
            val = self._value(prompt, text, props.get(key))
            if val is None:
                return text          # out of budget or not JSON: unclosed, as free decoding would end
            text += val
