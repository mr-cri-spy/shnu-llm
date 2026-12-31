"""analyze_misses sorts held-out misses by type (CPU only, no model)."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import analyze_misses as AM  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {}, "unit": {}},
                                                 "required": ["city"]}}]


def case(i, cat, user, ref):
    return {"id": i, "category": cat, "reference": ref,
            "messages": [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": user}]}


def call(**a):
    return TC.format_call("get_weather", a)


def test_types_and_reference_check():
    cases = [case("a", "glaive_call", "Weather in Paris?", call(city="Paris")),
             case("b", "glaive_call", "Weather in Rome?", call(city="Rome")),
             case("c", "glaive_call", "Weather in Oslo?", call(city="Oslo")),
             case("d", "glaive_call", "What's the weather?", call(city="Berlin")),
             case("e", "glaive_call", "Weather in Lima?", call(city="Lima")),
             case("a", "glaive_no_call", "Hi", "Hello there, nice to meet you.")]
    rows = [{"id": "a", "category": "glaive_call", "correct": True, "error": "ok", "reply": call(city="Paris")},
            {"id": "b", "category": "glaive_call", "correct": False, "error": "wrong_values", "reply": call(city="rome")},
            {"id": "c", "category": "glaive_call", "correct": False, "error": "extra_args",
             "reply": call(city="Oslo", unit="c")},
            {"id": "d", "category": "glaive_call", "correct": False, "error": "no_call",
             "reply": "Which city would you like the weather for?"},
            {"id": "e", "category": "glaive_call", "correct": False, "error": "no_call", "reply": "It is sunny."},
            {"id": "a", "category": "glaive_no_call", "correct": False, "error": "called", "reply": call(city="Hi")}]
    r = AM.analyse(cases, rows)
    m = r["call_misses"]
    assert m["wrong values: format only"]["n"] == 1
    assert m["extra optional args"]["n"] == 1
    assert m["answered in words: asks the user for details"]["n"] == 1
    assert m["answered in words: answers in words"]["n"] == 1
    assert m["answered in words: asks the user for details"]["reference_invents_values"] == 1   # Berlin never said
    assert r["reference_checks"]["hit"] == {"n": 1, "reference_has_value_not_in_request": 0}
    assert r["no_call_misses"]["reference answers in words"]["n"] == 1
    assert r["call_miss_total"] == 4 and r["joined"] == 6
    AM.print_report(r)
    json.dumps(r)


def test_promise_then_call():
    conv = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "Sure, let me check that for you."},
            {"role": "assistant", "content": call(city="Oslo")}]
    assert AM.next_is_call(conv, 2)
    assert AM.reply_kind("Sure, let me calculate that for you.") == "promises to act (no call yet)"
    assert AM.first_turn_shapes([{"source": "glaive", "messages": conv}]) == {"promise, then call": 1}
    end = conv[:3] + [{"role": "user", "content": "thanks"}]
    assert AM.first_turn_shapes([{"source": "glaive", "messages": end}]) == {"no call (promise), then user": 1}
    c = {"id": "z", "category": "glaive_no_call", "messages": conv[:2], "reference": conv[2]["content"]}
    r = AM.analyse([c], [{"id": "z", "category": "glaive_no_call", "correct": False, "error": "called",
                          "reply": call(city="Oslo")}], convs=[{"id": "z", "messages": conv}])
    assert r["reference_checks"]["glaive_no_call"] == {"miss / next turn is a call": 1}
    assert list(r["no_call_misses"]) == ["reference promises to act (no call yet) (next turn calls)"]
