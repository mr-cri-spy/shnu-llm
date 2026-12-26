"""EXP-024 Handoff two epochs: registration (only train.epochs changes vs EXP-023), the reported error types,
and the kernel."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import toolcall as TC  # noqa: E402
from test_exp016 import load  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp024.json")))
E23 = json.load(open(os.path.join(ROOT, "configs", "exp023.json")))


def test_registration_changes_only_epochs():
    assert EXP["experiment"]["id"] == "EXP-024" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp023.json"
    assert EXP["train"]["epochs"] == 2 and E23["train"]["epochs"] == 1
    assert {k: v for k, v in EXP["train"].items() if k != "epochs"} == {k: v for k, v in E23["train"].items() if k != "epochs"}
    for k in ("model", "data", "eval", "gates"):
        assert EXP[k] == E23[k], k
    assert EXP["output"]["file"] == "exp024_handoff.pt" and EXP["output"]["version_tag"] == "exp024-handoff"
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_call_error_types():
    R = load("run024e", "scripts/run_exp022.py")
    ref = TC.format_call("get_weather", {"city": "Pune", "unit": "c"})
    case = {"category": "glaive_call", "reference": ref}
    assert R.call_error(case, ref) == "ok"
    assert R.call_error(case, "It is sunny.") == "no_call"
    assert R.call_error(case, TC.HANDOFF) == "handoff"
    assert R.call_error(case, '<tool_call>{"name": "get_weather", "arguments": {"city": "Pu') == "unclosed"
    assert R.call_error(case, "<tool_call>{oops}</tool_call>") == "unparsed"
    assert R.call_error(case, TC.format_call("get_time", {"city": "Pune", "unit": "c"})) == "wrong_name"
    assert R.call_error(case, TC.format_call("get_weather", {"city": "Pune"})) == "missing_args"
    assert R.call_error(case, TC.format_call("get_weather", {"city": "Pune", "unit": "c", "x": 1})) == "extra_args"
    assert R.call_error(case, TC.format_call("get_weather", {"city": "Delhi", "unit": "c"})) == "wrong_values"
    assert R.call_error({"category": "irrelevance"}, ref) == "called"
    assert R.call_error({"category": "irrelevance"}, "No tool fits.") == "ok"
    bf = {"category": "simple_python", "answer": [{"area": {"base": [10], "height": [5], "unit": ["", "cm"]}}]}
    assert R.call_error(bf, TC.format_call("area", {"base": 10})) == "missing_args"
    assert R.call_error(bf, TC.format_call("area", {"base": 11, "height": 5})) == "wrong_values"
    assert R.call_error(bf, TC.format_call("area", {"base": 10, "height": 5, "depth": 1})) == "extra_args"
    assert R.error_counts([{"category": "a", "error": "ok"}, {"category": "a", "error": "ok"}, {"category": "b"}]) == {"a": {"ok": 2}}


def test_kernel_points_at_exp024():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp024_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp024.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp024"' in src and "tests/test_exp024.py" in src and 'COMMIT = "@@COMMIT@@"' in src
