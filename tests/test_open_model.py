"""EXP-031 adapter between SHNU cases and an open chat model (no transformers needed)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import open_model as OM  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402

TOOLS = [{"name": "get_weather", "description": "weather", "parameters": {"type": "object",
          "properties": {"city": {"type": "string"}}, "required": ["city"]}}]


def test_to_chat_moves_tools_and_past_calls():
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)},
            {"role": "user", "content": "Weather in Mysore?"},
            {"role": "assistant", "content": TC.format_call("get_weather", {"city": "Mysore"})},
            {"role": "tool", "content": "{\"temp\": 30}"},
            {"role": "assistant", "content": "It is 30 degrees."},
            {"role": "user", "content": "And Delhi?"}]
    chat, tools = OM.to_chat(msgs)
    assert tools == [{"type": "function", "function": TOOLS[0]}]
    assert chat[0] == {"role": "system", "content": OM.SYSTEM}
    assert chat[2]["tool_calls"][0]["function"] == {"name": "get_weather", "arguments": {"city": "Mysore"}}
    assert chat[3] == {"role": "tool", "content": "{\"temp\": 30}"} and chat[4]["content"] == "It is 30 degrees."


def test_to_chat_without_tools_gets_plain_system():
    chat, tools = OM.to_chat([{"role": "user", "content": "hi"}])
    assert tools is None and chat[0] == {"role": "system", "content": OM.CHAT_SYSTEM}


def test_from_reply_formats():
    q = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Mysore"}}\n</tool_call>'
    assert TC.parse_call(OM.from_reply(q)) == {"name": "get_weather", "arguments": {"city": "Mysore"}}
    s = '<tool_call>\n{"name": "get_weather", "arguments": "{\\"city\\": \\"Mysore\\"}"}\n</tool_call>'
    assert TC.parse_call(OM.from_reply(s)) == {"name": "get_weather", "arguments": {"city": "Mysore"}}
    assert OM.from_reply(" <handoff/> ") == TC.HANDOFF and TC.is_handoff(OM.from_reply("<handoff/>"))
    assert OM.from_reply("It is sunny.") == "It is sunny."
    two = q + "\n" + q
    r = OM.from_reply(two)
    assert TC.is_call(r) and TC.parse_call(r) is None
    cut = '<tool_call>\n{"name": "get_weather", "argu'
    r = OM.from_reply(cut)
    assert TC.is_call(r) and TC.CLOSE not in r
    bad = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Mysore"}, "x": 1}\n</tool_call>'
    assert TC.parse_call(OM.from_reply(bad)) is None and TC.is_call(OM.from_reply(bad))
