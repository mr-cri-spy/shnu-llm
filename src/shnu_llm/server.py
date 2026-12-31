"""Minimal stdlib HTTP inference server (no extra dependencies).

  GET  /health    -> {"status": "ok", "model": <label>, ...}
  POST /generate  -> {"prompt": str, "max_new_tokens": int, "temperature": float,
                      "top_k": int|null, "top_p": float|null,
                      "repetition_penalty": float (default 1.2, range [1, 2])}
  POST /chat      -> {"messages": [{"role": "system"|"user"|"assistant"|"tool", "content": str}],
                      "tools": [{"name": str, ...}] (optional), "max_new_tokens": int,
                      "repetition_penalty": float (default 1.2, range [1, 2]),
                      "guided_calls": bool (default true)}
                     returns {"message": {"role": "assistant", "content": str},
                              "tool_call": {"name", "arguments"} | null, "new_tokens": int}
                     Greedy, routed decoding (toolcall.routed_generate, EXP-018): a reply that opens
                     <tool_call> is decoded plainly; any other reply gets the repetition penalty.
                     With a ``tool_caller`` (open_model.ToolCaller) and ``tools`` in the request, the tool-call
                     model decides first: a call or <handoff/> is returned as is (``route``: "tool_caller");
                     any other reply it writes is dropped, and SHNU writes the answer without the tool list
                     (``route``: "shnu"). Users only ever read SHNU's words.
                     With tools and guided_calls (EXP-025), a reply that opens a call is decoded again
                     against the listed schemas (shnu_llm.guided): the name comes from the list, keys
                     from the tool's parameters (required ones first), values by declared type, so a
                     call that closes is valid JSON for a listed tool. A string value may also be copied
                     from the last user message (EXP-026); the prompt is scored once (prefix cache).

Safety limits (all configurable, all enforced before generation starts):
  * request body <= max_body_bytes (413), prompt <= max_input_chars (413) and
    <= max_input_tokens tokens (413)
  * max_new_tokens <= max_new_tokens_cap (400)
  * wall-clock timeout per request, enforced inside the decode loop (504)
  * one generation at a time; others get 503 (the model is a single CPU resource)
This is a research model, not an assistant: no auth, no TLS, no rate limiting by client.
Put it behind a reverse proxy before exposing it beyond localhost.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch


@dataclass
class Limits:
    max_body_bytes: int = 16 * 1024
    max_input_chars: int = 4000
    max_input_tokens: int = 256
    max_new_tokens_cap: int = 256
    timeout_s: float = 30.0
    max_tool_input_tokens: int = 4096      # the tool-call model's prompt (tool list included)


# Default decoding penalty: EXP-002/003 found 1.2 reduced looping on every v0.2.0 metric
# (greedy); see docs/experiments/EXP-003_RESULTS.md. Clients may pass 1.0 to disable.
DEFAULT_REPETITION_PENALTY = 1.2


def trim_history(msgs, fits):
    """Drop the oldest turns (never a system turn or the last turn) until ``fits(msgs)`` holds.
    Returns (messages, turns dropped), or (None, n) when even the system turns and the last turn do not fit."""
    msgs = list(msgs)
    dropped = 0
    while not fits(msgs):
        k = next((i for i, m in enumerate(msgs[:-1]) if m["role"] != "system"), None)
        if k is None:
            return None, dropped
        del msgs[k]
        dropped += 1
    return msgs, dropped


def make_server(model, tokenizer, host: str = "127.0.0.1", port: int = 8000,
                limits: Limits | None = None, model_label: str = "unlabelled",
                use_cache: bool = True, tool_caller=None) -> ThreadingHTTPServer:
    lim = limits or Limits()
    busy = threading.Lock()
    eos_id = tokenizer.token_to_id("<eos>")

    class Handler(BaseHTTPRequestHandler):
        server_version = "shnu-server/0.1"

        def log_message(self, *a):          # quiet; callers can wrap if they want logs
            pass

        def _send(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok", "model": model_label,
                                 "limits": lim.__dict__})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/generate", "/chat"):
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._send(411, {"error": "Content-Length required"})
            if n < 0 or n > lim.max_body_bytes:
                return self._send(413, {"error": f"body exceeds {lim.max_body_bytes} bytes"})
            try:
                req = json.loads(self.rfile.read(n))
                assert isinstance(req, dict)
            except Exception:
                return self._send(400, {"error": "body must be a JSON object"})
            if self.path == "/chat":
                return self._chat(req)
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return self._send(422, {"error": "'prompt' must be a non-empty string"})
            try:
                new = int(req.get("max_new_tokens", 64))
                temp = float(req.get("temperature", 0.8))
                top_k = req.get("top_k"); top_k = None if top_k is None else int(top_k)
                top_p = req.get("top_p"); top_p = None if top_p is None else float(top_p)
                rep = float(req.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
            except (TypeError, ValueError):
                return self._send(422, {"error": "invalid numeric parameter"})
            if not 1 <= new <= lim.max_new_tokens_cap:
                return self._send(400, {"error": f"max_new_tokens must be in [1, {lim.max_new_tokens_cap}]"})
            if not 0.0 <= temp <= 5.0 or (top_k is not None and top_k < 1) or \
               (top_p is not None and not 0.0 <= top_p <= 1.0):
                return self._send(422, {"error": "temperature/top_k/top_p out of range"})
            if not 1.0 <= rep <= 2.0:
                return self._send(422, {"error": "repetition_penalty must be in [1.0, 2.0]"})
            if len(prompt) > lim.max_input_chars:
                return self._send(413, {"error": f"prompt exceeds {lim.max_input_chars} characters"})
            ids = tokenizer.encode(prompt).ids
            if len(ids) > lim.max_input_tokens:
                return self._send(413, {"error": f"prompt exceeds {lim.max_input_tokens} tokens"})
            if not ids:
                ids = [tokenizer.token_to_id("<bos>")]
            if not busy.acquire(blocking=False):
                return self._send(503, {"error": "busy: one generation at a time"})
            try:
                deadline = time.monotonic() + lim.timeout_s
                out = model.generate(torch.tensor([ids]), new, temperature=temp, top_k=top_k,
                                     top_p=top_p, eos_id=eos_id, use_cache=use_cache,
                                     repetition_penalty=rep,
                                     stop_fn=lambda: time.monotonic() > deadline)
                if time.monotonic() > deadline:
                    return self._send(504, {"error": f"generation exceeded {lim.timeout_s}s"})
                gen_ids = out[0].tolist()[len(ids):]
                self._send(200, {"text": tokenizer.decode(out[0].tolist()),
                                 "new_tokens": len(gen_ids), "model": model_label})
            finally:
                busy.release()

        def _chat(self, req: dict):
            from . import toolcall as TC
            from .sft import render_prompt
            msgs, tools = req.get("messages"), req.get("tools")
            if not isinstance(msgs, list) or not msgs or not all(
                    isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"].strip()
                    and m.get("role") in ("system", "user", "assistant", "tool") for m in msgs):
                return self._send(422, {"error": "'messages' must be a non-empty list of {role, content}"})
            if msgs[-1]["role"] not in ("user", "tool"):
                return self._send(422, {"error": "last message must be from the user or a tool"})
            plain_msgs = msgs                   # the conversation without the tool list (SHNU's words)
            if tools is not None:
                if not isinstance(tools, list) or not all(isinstance(t, dict) and isinstance(t.get("name"), str)
                                                          for t in tools):
                    return self._send(422, {"error": "'tools' must be a list of objects with a 'name'"})
                head = TC.system_prompt(tools)
                if msgs[0]["role"] == "system":
                    msgs = [{"role": "system", "content": head + "\n\n" + msgs[0]["content"]}] + msgs[1:]
                else:
                    msgs = [{"role": "system", "content": head}] + msgs
            try:
                new = int(req.get("max_new_tokens", min(128, lim.max_new_tokens_cap)))
                rep = float(req.get("repetition_penalty", DEFAULT_REPETITION_PENALTY))
            except (TypeError, ValueError):
                return self._send(422, {"error": "invalid numeric parameter"})
            if not 1 <= new <= lim.max_new_tokens_cap:
                return self._send(400, {"error": f"max_new_tokens must be in [1, {lim.max_new_tokens_cap}]"})
            if not 1.0 <= rep <= 2.0:
                return self._send(422, {"error": "repetition_penalty must be in [1.0, 2.0]"})
            guided = req.get("guided_calls", True)
            if not isinstance(guided, bool):
                return self._send(422, {"error": "'guided_calls' must be true or false"})
            if tools and tool_caller is not None:
                if tool_caller.prompt_len(msgs) > lim.max_tool_input_tokens:
                    return self._send(413, {"error": f"conversation exceeds {lim.max_tool_input_tokens} tool-model tokens"})
                if not busy.acquire(blocking=False):
                    return self._send(503, {"error": "busy: one generation at a time"})
                try:
                    deadline = time.monotonic() + lim.timeout_s
                    decision = tool_caller.decide(msgs, stop_fn=lambda: time.monotonic() > deadline)
                    if time.monotonic() > deadline:
                        return self._send(504, {"error": f"generation exceeded {lim.timeout_s}s"})
                finally:
                    busy.release()
                if TC.is_handoff(decision) or TC.parse_call(decision) is not None:
                    return self._send(200, {"message": {"role": "assistant", "content": decision},
                                            "tool_call": TC.parse_call(decision), "handoff": TC.is_handoff(decision),
                                            "new_tokens": 0, "route": "tool_caller", "model": model_label,
                                            "tool_model": tool_caller.label})
                msgs, tools, guided = plain_msgs, None, False   # no call: SHNU answers in words
            def fits(ms):
                t = render_prompt(ms)
                return len(t) <= lim.max_input_chars and \
                    len(tokenizer.encode(t).ids) + 1 <= lim.max_input_tokens
            msgs, trimmed = trim_history(msgs, fits)   # oldest turns first; system and the last turn stay
            if msgs is None:
                return self._send(413, {"error": f"the last message alone exceeds {lim.max_input_tokens} tokens "
                                                 f"or {lim.max_input_chars} characters"})
            text_in = render_prompt(msgs)
            ids = [tokenizer.token_to_id("<bos>")] + tokenizer.encode(text_in).ids
            if not busy.acquire(blocking=False):
                return self._send(503, {"error": "busy: one generation at a time"})
            try:
                deadline = time.monotonic() + lim.timeout_s
                out = TC.routed_generate(model, torch.tensor([ids]), new, tokenizer, eos_id, rep,
                                         use_cache=use_cache, stop_fn=lambda: time.monotonic() > deadline)
                if time.monotonic() > deadline:
                    return self._send(504, {"error": f"generation exceeded {lim.timeout_s}s"})
                if eos_id in out:
                    out = out[:out.index(eos_id)]
                reply = tokenizer.decode(out).strip()
                if tools and guided and TC.is_call(reply):
                    from .guided import GuidedDecoder
                    dev = next(model.parameters()).device
                    with torch.no_grad():
                        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
                        reply = GuidedDecoder(model, tokenizer, str(dev), new, copy_values=True,
                                              prefix_cache=True,
                                              stop_fn=lambda: time.monotonic() > deadline).call(
                                                  ids, tools, copy_from=last_user)
                    out = tokenizer.encode(reply).ids
                    if time.monotonic() > deadline:
                        return self._send(504, {"error": f"generation exceeded {lim.timeout_s}s"})
                self._send(200, {"message": {"role": "assistant", "content": reply},
                                 "tool_call": TC.parse_call(reply), "handoff": TC.is_handoff(reply),
                                 "new_tokens": len(out), "route": "shnu", "model": model_label,
                                 "trimmed_turns": trimmed})
            finally:
                busy.release()

    return ThreadingHTTPServer((host, port), Handler)
