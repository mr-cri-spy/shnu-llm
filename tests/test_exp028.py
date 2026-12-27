"""EXP-028 APIGen data: registration (only APIGen rows are added to train; EXP-023 recipe, EXP-026 decoding), the
APIGen rewrite (both tool shapes, single calls only), the data build adding them after the leakage filter, and
the kernel."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from test_exp016 import load, tok  # noqa: E402,F401
from test_exp022 import _bfcl_dir, _ta_row  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp028.json")))
E26 = json.load(open(os.path.join(ROOT, "configs", "exp026.json")))

XLAM = json.dumps([{"name": "peers", "description": "Peers of a stock.",
                    "parameters": {"symbol": {"description": "Ticker.", "type": "str", "default": ""}}},
                   {"name": "web_chain_details", "description": "Chain details.",
                    "parameters": {"chain_slug": {"description": "Slug.", "type": "str, optional", "default": "eth"},
                                   "ids": {"description": "Ids.", "type": "List[int]"}}}])
OPENAI = json.dumps([{"type": "function", "function": {"name": "roll_array", "description": "Rolls.", "parameters": {
    "type": "object", "properties": {"arr": {"type": "array", "items": {"type": "integer"}}, "k": {"type": "integer"}},
    "required": ["arr", "k"]}}}])


def test_registration_adds_only_apigen_rows():
    assert EXP["experiment"]["id"] == "EXP-028" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and "trained" not in EXP
    for k in ("model", "train", "gates", "subject"):
        assert EXP[k] == E26[k], k
    assert {k: v for k, v in EXP["data"].items() if k != "apigen"} == E26["data"]
    ag = EXP["data"]["apigen"]
    assert ag["license"] == "cc-by-4.0" and ag["train"] == 15000 and ag["val"] == 0 and ag["candidates"] >= ag["train"]
    assert EXP["eval"]["call_decoding"] == "guided_copy" and EXP["eval"]["prefix_cache"] is True
    assert EXP["eval"].get("name_scoring", "sum") == "sum"
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_apigen_rewrite_both_shapes():
    m, st = H.apigen_conversation({"query": "Details for ethereum chain ids 1 and 2?", "tools": XLAM,
                                   "answers": '[{"name": "web_chain_details", "arguments": {"chain_slug": "ethereum", "ids": [1, 2]}}]'})
    assert st == "ok" and [x["role"] for x in m] == ["system", "user", "assistant"]
    tools = TC.tools_from_system(m[0]["content"])
    p = tools[1]["parameters"]
    assert p["properties"]["ids"]["type"] == "array" and p["properties"]["chain_slug"]["type"] == "string"
    assert p["required"] == ["ids"] and tools[0]["parameters"]["required"] == ["symbol"]
    assert TC.parse_call(m[2]["content"]) == {"name": "web_chain_details", "arguments": {"chain_slug": "ethereum", "ids": [1, 2]}}
    m, st = H.apigen_conversation({"query": "Roll [1, 2, 3] by 2.", "tools": OPENAI,
                                   "answers": '[{"name": "roll_array", "arguments": {"arr": [1, 2, 3], "k": 2}}]'})
    assert st == "ok" and TC.tools_from_system(m[0]["content"])[0]["parameters"]["required"] == ["arr", "k"]


def test_apigen_drops():
    two = '[{"name": "peers", "arguments": {"symbol": "A"}}, {"name": "peers", "arguments": {"symbol": "B"}}]'
    assert H.apigen_conversation({"query": "Peers of A and B?", "tools": XLAM, "answers": two})[1] == "multi_call"
    assert H.apigen_conversation({"query": "Peers?", "tools": XLAM, "answers": "I cannot help."})[1] == "not_a_call"
    assert H.apigen_conversation({"query": "x?", "tools": XLAM,
                                  "answers": '[{"name": "nope", "arguments": {}}]'})[1] == "unknown_tool"
    assert H.apigen_conversation({"query": "x?", "tools": "not json", "answers": "[]"})[1] == "no_tools"
    assert H.apigen_conversation({"query": "株価?", "tools": XLAM,
                                  "answers": '[{"name": "peers", "arguments": {"symbol": "A"}}]'})[1] == "not_english"


def test_data_build_adds_apigen_to_train_only(tmp_path, tok, monkeypatch):
    t, tpath = tok
    monkeypatch.setenv("SHNU_EXP_CONFIG", "configs/exp028.json")
    R21 = load("run021g", "scripts/run_exp021.py")
    bf = _bfcl_dir(tmp_path, R21)
    rows = [_ta_row(("user", f"Trends {i}?"), ("assistant", f'[Market Trends API(trend_type="T{i}")]')) for i in range(6)]
    ta = tmp_path / "toolace.json"
    ta.write_text(json.dumps(rows))
    ag = tmp_path / "apigen.jsonl"
    with open(ag, "w") as f:
        for i in range(8):
            f.write(json.dumps({"query": f"Peers of stock {i}?", "tools": XLAM,
                                "answers": json.dumps([{"name": "peers", "arguments": {"symbol": f"S{i}"}}])}) + "\n")
        f.write(json.dumps({"query": "two", "tools": XLAM, "answers": "[]"}) + "\n")
    P = load("prep28", "scripts/prepare_sft_exp022.py")
    P.EXP["data"] = dict(P.EXP["data"], toolace_min_converted=6)
    P.APIGEN = dict(P.APIGEN, candidates=7, train=5)
    out = tmp_path / "sft"
    rc = P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(out), "--local-toolace", str(ta),
                 "--local-apigen", str(ag), "--skip-exp016-sources", "--handoff-train", "1", "--distract-train", "1",
                 "--val-cap", "1", "--block-size", "4096"])
    assert rc == 0
    st = json.load(open(out / "stats.json"))
    assert st["sources"]["apigen"]["kept"] == 7 and st["sources"]["apigen"]["train_used"] == 5
    assert st["train"]["by_source"]["apigen"] == 5 and st["val"]["by_source"]["apigen"] == 0
    P.APIGEN = dict(P.APIGEN, candidates=7, train=9)
    assert P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(tmp_path / "s2"), "--local-toolace", str(ta),
                   "--local-apigen", str(ag), "--skip-exp016-sources", "--block-size", "4096"]) == 6


def test_runner_reads_exp028_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp028.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.guided_on(), R.EXP['output']['file'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp028", "True", "exp028_handoff.pt"]


def test_kernel_points_at_exp028_and_trains():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp028_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp028.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp028"' in src and "tests/test_exp028.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and "--trained-ckpt" not in src and "EXP028 DONE" in src
