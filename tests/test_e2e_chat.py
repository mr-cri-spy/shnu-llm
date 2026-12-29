"""scripts/e2e_chat.py: the launch check sends held-out cases to the real /chat over HTTP and scores them."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.inference import load_bundle  # noqa: E402

import e2e_chat as E  # noqa: E402

TOOLS = [{"name": "get_weather", "description": "w", "parameters": {"type": "object",
          "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
CALL = TC.format_call("get_weather", {"city": "Mysore"})


class _Caller:
    label = "fake"

    def prompt_len(self, m):
        return 10

    def decide(self, messages, stop_fn=None):
        return CALL if "weather" in messages[-1]["content"] else "fine words"


def _val():
    sysm = {"role": "system", "content": TC.system_prompt(TOOLS)}
    return [
        {"id": "g1", "source": "glaive", "messages": [sysm, {"role": "user", "content": "weather in Mysore?"},
                                                      {"role": "assistant", "content": CALL}]},
        {"id": "g2", "source": "glaive", "messages": [sysm, {"role": "user", "content": "tell a joke"},
                                                      {"role": "assistant", "content": "a fox"}]},
        {"id": "c1", "source": "dolly", "messages": [{"role": "user", "content": "the fox?"},
                                                     {"role": "assistant", "content": "quick"}]},
    ]


def test_split_tools_round_trips_the_tool_list():
    msgs, tools = E.split_tools(_val()[0]["messages"][:2])
    assert tools == TOOLS and msgs == [{"role": "user", "content": "weather in Mysore?"}]
    assert E.split_tools([{"role": "user", "content": "hi"}]) == ([{"role": "user", "content": "hi"}], None)


def test_run_scores_http_replies(bundle, tmp_path):
    d, cfg, _ = bundle
    model, tok, _ = load_bundle(d, cfg)
    res = E.run(model, tok, _Caller(), _val(), 5, 5, str(tmp_path / "o"))
    by = res["by_category"]
    assert by["glaive_call"]["ok"] == 1 and by["glaive_call"]["route"] == {"tool_caller": 1}
    assert by["glaive_no_call"]["route"] == {"shnu": 1} and by["glaive_no_call"]["ok"] == 1
    assert res["requests_not_200"] == 0 and res["chat"]["status"] == {"200": 1}
    rows = [json.loads(l) for l in open(tmp_path / "o" / "e2e_cases.jsonl")]
    assert {r["category"] for r in rows} == {"glaive_call", "glaive_no_call", "chat"}
