"""EXP-034: near-topic hand-off fills (train only), registration and kernel."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402

E = json.load(open(os.path.join(ROOT, "configs", "exp034.json")))
E33 = json.load(open(os.path.join(ROOT, "configs", "exp033.json")))
D = json.load(open(os.path.join(ROOT, "configs", "exp034_data.json")))
D30 = json.load(open(os.path.join(ROOT, "configs", "exp030.json")))


def T(name, desc, props=("x",)):
    return {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": {p: {"type": "string"} for p in props}}}


POOL = sorted([
    T("get_stock_price", "Get the current stock price of a company"),
    T("get_movie_details", "Get details of a movie by title"),
    T("convert_currency", "Convert an amount from one currency to another currency"),
    T("get_exchange_rate", "Get the exchange rate between two currency codes"),
    T("calculate_bmi", "Calculate the body mass index"),
    T("currency_converter_v2", "Convert currency amounts"),
], key=lambda t: t["name"])


def conv(cid, tool, ask):
    call = TC.format_call(tool["name"], {"x": "1"})
    return {"id": cid, "source": "glaive", "messages": [
        {"role": "system", "content": TC.system_prompt([tool])}, {"role": "user", "content": ask},
        {"role": "assistant", "content": call}]}


def test_near_pool_picks_a_nearby_tool_that_is_not_a_copy():
    near = H.NearPool(POOL)
    called = T("convert_currency_amount", "Convert an amount of money from one currency to another")
    got = near.draw(called, "Please convert 100 dollars to euros, the currency exchange", set(), H.rng_for("k"))
    assert [t["name"] for t in got] == ["get_exchange_rate"]      # convert_currency / currency_converter_v2 share name words
    assert near.draw(T("play_song", "Play a song"), "sing", set(), H.rng_for("k")) == []


def test_handoff_example_uses_near_fill_only_when_asked():
    c = conv("g-1", T("convert_currency_amount", "Convert an amount of money from one currency to another"),
             "Convert 100 USD to EUR using the exchange rate")
    old = H.handoff_example(c, POOL)
    assert "fill" not in old                                       # default path unchanged (val builds)
    new = H.handoff_example(c, POOL, near=H.NearPool(POOL))
    assert new["fill"] == "near" and new["messages"][-1]["content"] == TC.HANDOFF
    assert [t["name"] for t in TC.tools_from_system(new["messages"][0]["content"])] == ["get_exchange_rate"]
    far = H.handoff_example(conv("g-2", T("play_song", "Play a song"), "sing me a tune"), POOL, near=H.NearPool(POOL))
    assert far["fill"] == "random"
    assert far["messages"] == H.handoff_example(conv("g-2", T("play_song", "Play a song"), "sing me a tune"),
                                                POOL)["messages"]


def test_registration_changes_only_the_fill():
    assert E["experiment"]["id"] == "EXP-034" and E["experiment"]["status"] == "REGISTERED, NOT RUN"
    a, b = dict(E), dict(E33)
    for k in ("experiment", "data"):
        a.pop(k), b.pop(k)
    assert a == b
    assert E["data"]["build_config"] == "configs/exp034_data.json" and E["train"]["conversations"] == 48000
    d, d30 = json.loads(json.dumps(D)), json.loads(json.dumps(D30))
    assert d["data"]["augmentation"].pop("handoff_fill") == "near"
    d["data"]["augmentation"].pop("handoff_fill_note")
    d.pop("experiment"), d30.pop("experiment")
    assert d == d30
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "NearPool", "Kiran's yes", "500 near fills"):
        assert x in doc, x


def test_kernel():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp034_kernel.py")).read()
    assert 'SHNU_EXP_CONFIG="configs/exp034_data.json"' in src and 'SHNU_OPEN_CONFIG="configs/exp034.json"' in src
    assert 'OUT = "/kaggle/working/exp034"' in src and "EXP034 DONE" in src and "tests/test_exp034.py" in src
    assert "near < 500" in src
