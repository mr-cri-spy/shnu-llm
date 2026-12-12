"""Minimal stdlib HTTP inference server (no extra dependencies).

  GET  /health    -> {"status": "ok", "model": <label>, ...}
  POST /generate  -> {"prompt": str, "max_new_tokens": int, "temperature": float,
                      "top_k": int|null, "top_p": float|null,
                      "repetition_penalty": float (default 1.2, range [1, 2])}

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


# Default decoding penalty: EXP-002/003 found 1.2 reduced looping on every v0.2.0 metric
# (greedy); see docs/experiments/EXP-003_RESULTS.md. Clients may pass 1.0 to disable.
DEFAULT_REPETITION_PENALTY = 1.2


def make_server(model, tokenizer, host: str = "127.0.0.1", port: int = 8000,
                limits: Limits | None = None, model_label: str = "unlabelled",
                use_cache: bool = True) -> ThreadingHTTPServer:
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
            if self.path != "/generate":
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

    return ThreadingHTTPServer((host, port), Handler)
