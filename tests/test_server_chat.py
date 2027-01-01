"""/chat endpoint: chat template, tool list in the system turn, routed decoding, validation."""
import os
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.inference import load_bundle  # noqa: E402
from shnu_llm.server import Limits, make_server  # noqa: E402
from shnu_llm.sft import render_prompt  # noqa: E402
from test_server import call  # noqa: E402


@pytest.fixture()
def chat_srv(bundle):
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    s = make_server(model, tok, port=0, limits=Limits(max_input_chars=2000, max_input_tokens=400,
                                                      max_new_tokens_cap=16, max_body_bytes=4096,
                                                      timeout_s=10),
                    model_label="smoke chat")
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s, model, tok
    s.shutdown()
    s.server_close()


def test_chat_matches_local_routed_decoding(chat_srv):
    s, model, tok = chat_srv
    msgs = [{"role": "user", "content": "the quick brown fox"}]
    tools = [{"name": "jump", "parameters": {}}]
    code, j = call(s.server_address[1], "/chat", {"messages": msgs, "tools": tools, "max_new_tokens": 8})
    assert code == 200 and j["message"]["role"] == "assistant" and j["new_tokens"] <= 8
    full = [{"role": "system", "content": TC.system_prompt(tools)}] + msgs
    ids = [tok.token_to_id("<bos>")] + tok.encode(render_prompt(full)).ids
    eos = tok.token_to_id("<eos>")
    ref = TC.routed_generate(model, torch.tensor([ids]), 8, tok, eos, 1.2)
    ref = ref[:ref.index(eos)] if eos in ref else ref
    assert j["message"]["content"] == tok.decode(ref).strip()
    assert j["tool_call"] == TC.parse_call(j["message"]["content"])


def test_chat_validation(chat_srv):
    s, *_ = chat_srv
    port = s.server_address[1]
    assert call(port, "/chat", {"messages": []})[0] == 422
    assert call(port, "/chat", {"messages": [{"role": "bot", "content": "x"}]})[0] == 422
    assert call(port, "/chat", {"messages": [{"role": "user", "content": "hi"},
                                             {"role": "assistant", "content": "yo"}]})[0] == 422
    assert call(port, "/chat", {"messages": [{"role": "user", "content": "hi"}], "tools": [{"x": 1}]})[0] == 422
    assert call(port, "/chat", {"messages": [{"role": "user", "content": "hi"}], "max_new_tokens": 99})[0] == 400
    assert call(port, "/chat", {"messages": [{"role": "user", "content": "hi"}],
                                "repetition_penalty": 3})[0] == 422
    assert call(port, "/chat", {"messages": [{"role": "user", "content": "x" * 2100}]})[0] == 413


def test_chat_guided_call_is_valid_for_listed_tool(bundle, monkeypatch):
    """EXP-025 in /chat: once the reply opens a call, the call is decoded against the listed schema."""
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    s = make_server(model, tok, port=0, limits=Limits(max_input_chars=2000, max_input_tokens=400,
                                                      max_new_tokens_cap=200, timeout_s=30), model_label="g")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        opened = tok.encode(TC.OPEN).ids
        monkeypatch.setattr(TC, "routed_generate", lambda *a, **k: list(opened))
        port = s.server_address[1]
        msgs = [{"role": "user", "content": "the quick brown fox"}]
        tools = [{"name": "jump", "parameters": {"type": "object", "properties": {}}}]
        code, j = call(port, "/chat", {"messages": msgs, "tools": tools, "max_new_tokens": 200})
        assert code == 200 and j["tool_call"] == {"name": "jump", "arguments": {}}, j
        assert j["message"]["content"] == TC.format_call("jump", {})
        code, j = call(port, "/chat", {"messages": msgs, "tools": tools, "max_new_tokens": 200,
                                       "guided_calls": False})
        assert code == 200 and j["tool_call"] is None and j["message"]["content"] == TC.OPEN
        assert call(port, "/chat", {"messages": msgs, "guided_calls": "yes"})[0] == 422
        # EXP-026: a string argument closes, as the free value or a span copied from the user's message
        tools = [{"name": "jump", "parameters": {"type": "object", "properties": {"over": {"type": "string"}},
                                                 "required": ["over"]}}]
        code, j = call(port, "/chat", {"messages": msgs, "tools": tools, "max_new_tokens": 200})
        assert code == 200 and j["tool_call"] is not None and j["tool_call"]["name"] == "jump", j
        assert isinstance(j["tool_call"]["arguments"]["over"], str)
    finally:
        s.shutdown()
        s.server_close()


class _FakeCaller:
    """A stand-in tool-call model: returns a fixed SHNU-format reply and records what it saw."""
    label = "fake-caller"

    def __init__(self, reply):
        self.reply, self.seen = reply, None

    def prompt_len(self, messages):
        return 10

    def decide(self, messages, stop_fn=None):
        self.seen = messages
        return self.reply


def _router_srv(bundle, caller):
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    s = make_server(model, tok, port=0, limits=Limits(max_input_chars=2000, max_input_tokens=400,
                                                      max_new_tokens_cap=16, max_body_bytes=4096, timeout_s=10),
                    model_label="smoke chat", tool_caller=caller)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, model, tok


def test_router_returns_tool_model_call_and_handoff(bundle):
    tools = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    msgs = [{"role": "user", "content": "weather in Mysore"}]
    for reply, want_call, want_ho in ((TC.format_call("get_weather", {"city": "Mysore"}), True, False),
                                      (TC.HANDOFF, False, True)):
        c = _FakeCaller(reply)
        s, *_ = _router_srv(bundle, c)
        try:
            code, j = call(s.server_address[1], "/chat", {"messages": msgs, "tools": tools, "max_new_tokens": 8})
        finally:
            s.shutdown()
            s.server_close()
        assert code == 200 and j["route"] == "tool_caller" and j["handoff"] is want_ho
        assert (j["tool_call"] == {"name": "get_weather", "arguments": {"city": "Mysore"}}) is want_call
        assert TC.tools_from_system(c.seen[0]["content"]) == tools       # it saw the tool list


def test_router_drops_tool_model_words_and_shnu_answers(bundle):
    c = _FakeCaller("I am a different model, here is my answer.")
    s, model, tok = _router_srv(bundle, c)
    msgs = [{"role": "user", "content": "the quick brown fox"}]
    try:
        code, j = call(s.server_address[1], "/chat", {"messages": msgs, "tools": [{"name": "jump"}],
                                                      "max_new_tokens": 8})
        code2, j2 = call(s.server_address[1], "/chat", {"messages": msgs, "max_new_tokens": 8})
    finally:
        s.shutdown()
        s.server_close()
    assert code == 200 and j["route"] == "shnu" and "different model" not in j["message"]["content"]
    ids = [tok.token_to_id("<bos>")] + tok.encode(render_prompt(msgs)).ids          # no tool list
    eos = tok.token_to_id("<eos>")
    ref = TC.routed_generate(model, torch.tensor([ids]), 8, tok, eos, 1.2)
    ref = ref[:ref.index(eos)] if eos in ref else ref
    assert j["message"]["content"] == tok.decode(ref).strip()
    assert code2 == 200 and j2["route"] == "shnu" and j2["message"] == j["message"]   # no tools: no tool model


def test_trim_history_drops_oldest_turns_first():
    from shnu_llm.server import trim_history
    ms = [{"role": "system", "content": "s"}] + [{"role": r, "content": f"{r}{i}"}
                                                  for i, r in enumerate(["user", "assistant"] * 3)] + \
         [{"role": "user", "content": "last"}]
    out, n = trim_history(ms, lambda m: len(m) <= 3)
    assert n == 5 and [m["content"] for m in out] == ["s", "assistant5", "last"]
    out, n = trim_history(ms, lambda m: True)
    assert n == 0 and out == ms
    assert trim_history(ms, lambda m: False)[0] is None      # even system + last turn too long: refused
