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


class _Tok:
    """A stand-in tokenizer: one id per character, a template with turn markers."""
    def apply_chat_template(self, chat, tools=None, tokenize=False, add_generation_prompt=False):
        s = ("T" if tools else "") + "".join(f"<{m['role']}>{m.get('content','')}{'C' if m.get('tool_calls') else ''}|"
                                             for m in chat)
        return s + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_train_example_masks_all_but_assistant_turns():
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "w?"},
            {"role": "assistant", "content": TC.format_call("get_weather", {"city": "M"})},
            {"role": "tool", "content": "30"}, {"role": "assistant", "content": "hot"}]
    ex = OM.train_example(_Tok(), msgs, 10_000)
    text = "".join(chr(i) for i in ex["inp"])
    tgt = "".join(chr(i) for i, l in zip(ex["inp"], ex["lab"]) if l != -100)
    assert tgt == "C|hot|" and text.endswith("<assistant>hot|")
    assert OM.train_example(_Tok(), msgs, 10) is None
    assert OM.train_example(_Tok(), msgs[:2], 10_000) is None          # no assistant turn: nothing to learn


def test_tool_caller_runs_a_tiny_model(tmp_path):
    tr = __import__("pytest").importorskip("transformers")
    import torch
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from test_exp016 import TEXTS  # noqa: F401  (the shared tokenizer fixture lives there)
    from shnu_llm.tokenizer import train_tokenizer
    tpath = str(tmp_path / "tok.json")
    train_tokenizer(TEXTS * 5, 300, tpath)
    ht = tr.PreTrainedTokenizerFast(tokenizer_file=tpath, eos_token="<eos>", pad_token="<pad>", bos_token="<bos>")
    ht.chat_template = ("{% if tools %}TOOLS {{ tools | tojson }}\n{% endif %}{% for m in messages %}{{ m.role }}: "
                        "{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}")
    cfg = tr.Qwen2Config(vocab_size=len(ht), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096,
                         eos_token_id=ht.eos_token_id, pad_token_id=ht.pad_token_id)
    torch.manual_seed(0)
    tc = OM.ToolCaller(tr.Qwen2ForCausalLM(cfg).eval(), ht, max_new=5)
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "weather?"}]
    assert tc.prompt_len(msgs) > 0 and isinstance(tc.decide(msgs), str)
    assert isinstance(tc.decide(msgs, stop_fn=lambda: True), str)


def test_promise_guard_decodes_a_promise_again_as_a_call():
    class _T:
        def apply_chat_template(self, chat, tools=None, tokenize=False, add_generation_prompt=True):
            return "P"
    seen = []
    call = '\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'

    def gen(prompt, stop_fn=None):
        seen.append(prompt)
        return call if prompt.endswith("<tool_call>") else "Sure, let me check the weather for you."
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "weather in Oslo?"}]
    tc = OM.ToolCaller(None, _T())
    tc._generate = gen
    assert TC.parse_call(tc.decide(msgs)) == {"name": "get_weather", "arguments": {"city": "Oslo"}}
    assert seen == ["P", "P<tool_call>"]
    off = OM.ToolCaller(None, _T(), promise_guard=False)
    off._generate = gen
    assert off.decide(msgs) == "Sure, let me check the weather for you."
    plain = OM.ToolCaller(None, _T())
    plain._generate = lambda p, s=None: "Which city do you mean?"       # a question is left alone
    assert plain.decide(msgs) == "Which city do you mean?"
    notools = OM.ToolCaller(None, _T())
    notools._generate = gen
    assert notools.decide([{"role": "user", "content": "hi"}]) == "Sure, let me check the weather for you."


def test_generate_turns_off_the_base_models_repetition_penalty():
    """Qwen's generation_config.json sets repetition_penalty 1.1; the gate eval decodes with 1.0, so /chat must too."""
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class _Tok:
        eos_token_id, pad_token_id = 0, 0

        def __call__(self, prompt, return_tensors=None, add_special_tokens=False):
            class _E(dict):
                def to(self, d):
                    return self
            return _E(input_ids=torch.tensor([[5, 6]]))

        def decode(self, ids, skip_special_tokens=True):
            return "x"
    seen = {}

    class _M:
        def generate(self, **kw):
            seen.update(kw)
            return torch.tensor([[5, 6, 7, 0]])
    tc = OM.ToolCaller(_M(), _Tok())
    assert tc._generate("P") == "x"
    assert seen["repetition_penalty"] == 1.0 and seen["do_sample"] is False
