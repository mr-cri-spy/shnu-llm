import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from shnu_llm.inference import load_bundle
from shnu_llm.server import Limits, make_server


def call(port, path, body=None, raw=None, method=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture()
def srv(bundle):
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    s = make_server(model, tok, port=0, limits=Limits(max_input_chars=100, max_input_tokens=20,
                                                      max_new_tokens_cap=16, max_body_bytes=512,
                                                      timeout_s=10),
                    model_label="smoke-size random-init")
    t = threading.Thread(target=s.serve_forever, daemon=True); t.start()
    yield s, model, tok
    s.shutdown(); s.server_close()


def test_health(srv):
    s, *_ = srv
    code, j = call(s.server_address[1], "/health")
    assert code == 200 and j["status"] == "ok" and "smoke" in j["model"]


def test_generate_ok_and_matches_local_greedy(srv):
    s, model, tok = srv
    import torch
    code, j = call(s.server_address[1], "/generate",
                   {"prompt": "the quick", "max_new_tokens": 8, "temperature": 0,
                    "repetition_penalty": 1.0})
    assert code == 200 and j["new_tokens"] <= 8
    ids = tok.encode("the quick").ids
    ref = model.generate(torch.tensor([ids]), 8, temperature=0.0, eos_id=tok.token_to_id("<eos>"))
    assert j["text"] == tok.decode(ref[0].tolist())


def test_default_repetition_penalty_is_applied(srv):
    s, model, tok = srv
    import torch
    from shnu_llm.server import DEFAULT_REPETITION_PENALTY
    assert DEFAULT_REPETITION_PENALTY == 1.2
    code, j = call(s.server_address[1], "/generate",
                   {"prompt": "the quick", "max_new_tokens": 12, "temperature": 0})
    ids = tok.encode("the quick").ids
    ref = model.generate(torch.tensor([ids]), 12, temperature=0.0, eos_id=tok.token_to_id("<eos>"),
                         repetition_penalty=1.2)
    assert code == 200 and j["text"] == tok.decode(ref[0].tolist())


@pytest.mark.parametrize("rp", [0.5, 0.99, 2.5])
def test_repetition_penalty_out_of_range_rejected(srv, rp):
    s, *_ = srv
    code, j = call(s.server_address[1], "/generate", {"prompt": "x", "max_new_tokens": 4, "repetition_penalty": rp})
    assert code == 422 and "repetition_penalty" in j["error"]


@pytest.mark.parametrize("body,code", [
    ({"prompt": "x", "max_new_tokens": 17}, 400),            # over cap
    ({"prompt": "x", "max_new_tokens": 0}, 400),
    ({"prompt": "a" * 101}, 413),                            # too many chars
    ({"prompt": " ".join(["a"] * 30)}, 413),                  # 59 chars, > 20 tokens
    ({"prompt": ""}, 422),
    ({"nope": 1}, 422),
    ({"prompt": "x", "temperature": "hot"}, 422),
    ({"prompt": "x", "top_p": 2}, 422),
])
def test_rejections(srv, body, code):
    s, *_ = srv
    body = {"max_new_tokens": 4, **body}
    got, j = call(s.server_address[1], "/generate", body)
    assert got == code and "error" in j


def test_bad_json_and_oversize_body(srv):
    s, *_ = srv
    assert call(s.server_address[1], "/generate", raw=b"{not json")[0] == 400
    assert call(s.server_address[1], "/generate", raw=b"[1,2]")[0] == 400
    assert call(s.server_address[1], "/generate", raw=b"x" * 600)[0] == 413


def test_unknown_route(srv):
    s, *_ = srv
    assert call(s.server_address[1], "/nope")[0] == 404


def test_timeout_returns_504(bundle):
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    s = make_server(model, tok, port=0, limits=Limits(timeout_s=0.0, max_new_tokens_cap=16))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        code, j = call(s.server_address[1], "/generate", {"prompt": "the quick", "max_new_tokens": 16})
        assert code == 504
    finally:
        s.shutdown(); s.server_close()
