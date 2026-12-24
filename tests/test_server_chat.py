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
