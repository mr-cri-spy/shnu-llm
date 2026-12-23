"""EXP-016: tool-call format, chat template with tool turns, data rewriting, runner smoke, kernel build."""
import hashlib
import importlib.util
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.sft import IGNORE_INDEX, tokenize_conversation, validate_messages  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer, train_tokenizer  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp016.json")))


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    e10 = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))
    assert EXP["base"]["required_step"] == e10["train"]["max_steps"]
    assert EXP["data"]["tokenizer_sha256"] == e10["model"]["tokenizer_sha256"]
    assert EXP["gates"]["G2_repetition_max"] == e10["gates"]["G2_repetition_max"]
    assert EXP["gates"]["G3_eosbanned_max"] == e10["gates"]["G3_eosbanned_max"]
    assert EXP["gates"]["G1_bpb_max"] == 2.183942


def test_toolcall_roundtrip_and_rejects():
    c = TC.format_call("get_weather", {"city": "Mysore"})
    assert TC.parse_call(c) == {"name": "get_weather", "arguments": {"city": "Mysore"}}
    assert TC.parse_call("  " + c + "\n") is not None
    for bad in (c + " extra", "text " + c, c + c, '<tool_call>{"name": "x"}</tool_call>',
                '<tool_call>{"name": "x", "arguments": "a"}</tool_call>', "<tool_call>not json</tool_call>", "hello"):
        assert TC.parse_call(bad) is None
    s = TC.system_prompt([{"name": "f", "parameters": {}}])
    assert TC.tools_from_system(s) == [{"name": "f", "parameters": {}}] and TC.tools_from_system("hi") is None


TEXTS = ["You can call tools. Get the weather in a city.", "### User:\n### Assistant:\n### Tool:\n### System:\n",
         '<tool_call>{"name": "get_weather", "arguments": {"city": "Mysore"}}</tool_call>',
         "The weather is sunny and warm today.", "Hello there, how can I help you?"] * 40


@pytest.fixture()
def tok(tmp_path):
    p = str(tmp_path / "t.json")
    train_tokenizer(iter(TEXTS), 400, p)
    return load_tokenizer(p), p


def _tool_conv():
    return [{"role": "system", "content": TC.system_prompt([{"name": "get_weather"}])},
            {"role": "user", "content": "Weather in Mysore?"},
            {"role": "assistant", "content": TC.format_call("get_weather", {"city": "Mysore"})},
            {"role": "tool", "content": '{"sky":"sunny"}'},
            {"role": "assistant", "content": "It is sunny."}]


def test_tool_turns_are_never_trained(tok):
    t, _ = tok
    msgs = _tool_conv()
    validate_messages(msgs)
    inp, lab = tokenize_conversation(t, msgs, 10_000)
    trained = t.decode([x for x in lab if x != IGNORE_INDEX])
    assert "sunny" in trained and "tool_call" in trained          # assistant turns are learned
    assert '"sky"' not in trained and "Weather in" not in trained   # tool output and user text are not
    with pytest.raises(ValueError):
        validate_messages([{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}])
    with pytest.raises(ValueError):
        validate_messages([{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}])


def test_glaive_and_dolly_rewrite():
    P = load("prep16", "scripts/prepare_sft_exp016.py")
    sysm = ('SYSTEM: You are a helpful assistant with access to the following functions. Use them if required - '
            '{"name": "get_news", "parameters": {"type": "object"}}  ')
    chat = ("USER: News for India?  ASSISTANT: <functioncall> {\"name\": \"get_news\", \"arguments\": '{\"country\": "
            "\"India\"}'} <|endoftext|>  FUNCTION RESPONSE: {\"h\": [\"a\"]}  ASSISTANT: Headline: a <|endoftext|>")
    m = P.glaive_conversation(sysm, chat)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant"]
    assert TC.parse_call(m[2]["content"]) == {"name": "get_news", "arguments": {"country": "India"}}
    assert TC.tools_from_system(m[0]["content"]) == [{"name": "get_news", "parameters": {"type": "object"}}]
    assert P.glaive_conversation(sysm, chat.replace('"get_news", "arguments"', '"other", "arguments"')) is None
    plain = P.glaive_conversation("SYSTEM: You are a helpful assistant, with no access to external functions.",
                                  "USER: hi ASSISTANT: hello <|endoftext|>")
    assert plain == [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert P.dolly_conversation({"instruction": "Q", "context": "C", "response": "A"})[0]["content"] == "Q\n\nC"
    assert P.dolly_conversation({"instruction": "Q", "context": "", "response": ""}) is None


def test_runner_smoke_keeps_base_untouched(tmp_path, tok):
    t, tpath = tok
    R = load("run016", "scripts/run_exp016.py")
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=128,
                     out_dir=str(tmp_path))
    torch.manual_seed(0)
    base = str(tmp_path / "base.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": cfg.__dict__, "step": 0}, base)
    before = hashlib.sha256(open(base, "rb").read()).hexdigest()
    fw = tmp_path / "fw"
    w = {s: SH.ShardWriter(str(fw), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": x} for i, x in enumerate(TEXTS)],
                          lambda ts: [e.ids for e in t.encode_batch(ts)], t.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(fw), {s: w[s].close() for s in w}, t.token_to_id("<eos>"), {})
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    rows = [{"id": f"c{i}", "source": "oasst1", "messages": chat} for i in range(6)] + \
           [{"id": f"g{i}", "source": "glaive", "messages": _tool_conv()} for i in range(4)]
    for sp in ("train", "val"):
        (sft / f"{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "out"
    R.main(["--base", base, "--tokenizer", tpath, "--sft", str(sft), "--fineweb", str(fw), "--out", str(out),
            "--windows", "3", "--device", "cpu", "--smoke"])
    assert hashlib.sha256(open(base, "rb").read()).hexdigest() == before          # base file untouched
    r = json.load(open(out / "exp016_result.json"))
    assert r["integrity"]["steps_done"] == r["integrity"]["steps_planned"] > 0
    assert r["tools"]["n_call_cases"] == 4 and r["chat"]["n"] == 6
    assert set(r["verdict"]) == {"G0", "G1", "G2", "G3", "G4", "G5", "PASS"}
    assert r["verdict"]["G5"] is False      # 4 cases < the registered 200
    ck = torch.load(out / "exp016_sft.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["version"] == "exp016-sft" and ck["exp016"]["base_sha256"] == before


def test_kernel_build(tmp_path):
    mkd = load("mkd", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp016_kernel.py"), "d" * 40, "someone", "shnu-exp016",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('{REPO}/scripts/prepare_sft_exp016.py')
            < src.index('{REPO}/scripts/run_exp016.py'))
