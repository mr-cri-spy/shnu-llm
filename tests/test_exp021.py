"""EXP-021 Gatekeeper: registration, BFCL conversion, simplified AST check, threshold choice, runner smoke,
kernel build."""
import hashlib
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import gatekeeper as GK  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from test_exp016 import _tool_conv, load, tok  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp021.json")))

ROW = {"id": "simple_python_0", "question": [[{"role": "user", "content": "Area of a triangle, base 10, height 5."}]],
       "function": [{"name": "calculate_triangle_area", "description": "Area of a triangle.",
                     "parameters": {"type": "dict", "properties": {"base": {"type": "integer"},
                                                                   "height": {"type": "float"},
                                                                   "unit": {"type": "string"}},
                                    "required": ["base", "height"]}}]}
GT = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert EXP["decoding"]["route_penalty"] == json.load(open(os.path.join(ROOT, "configs", "exp018.json")))["settings"][0]["route_penalty"]
    g = EXP["gates"]
    assert (g["G1_precision_min"], g["G1_coverage_min"], g["G2_precision_min"], g["G2_min_kept"]) == (0.95, 0.60, 0.90, 20)
    assert EXP["data"]["bfcl"]["commit"] == "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
    assert len(EXP["data"]["bfcl"]["files"]) == 5
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("0.95", "0.60", "0.90", "6ea57973", "REGISTERED, NOT RUN", "not the official"):
        assert x in doc


def test_bfcl_case_uses_shnu_tool_format():
    c = GK.bfcl_case(ROW, {"ground_truth": GT}, "simple_python")
    tools = TC.tools_from_system(c["messages"][0]["content"])
    assert tools[0]["name"] == "calculate_triangle_area"
    assert tools[0]["parameters"]["type"] == "object"
    assert tools[0]["parameters"]["properties"]["height"]["type"] == "number"
    assert c["messages"][1] == {"role": "user", "content": "Area of a triangle, base 10, height 5."}
    multi = dict(ROW, question=[[{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}]])
    assert GK.bfcl_case(multi, None, "simple_python") is None


def test_ast_match_rules():
    ok = {"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5.0}}
    assert GK.ast_match(ok, GT)                                               # int vs float, optional omitted
    assert GK.ast_match({**ok, "arguments": {"base": 10, "height": 5, "unit": "Units"}}, GT)   # string standardised
    assert not GK.ast_match({**ok, "name": "area"}, GT)                        # wrong name
    assert not GK.ast_match({**ok, "arguments": {"base": 10}}, GT)             # required missing
    assert not GK.ast_match({**ok, "arguments": {"base": 10, "height": 5, "color": "red"}}, GT)  # unknown param
    assert not GK.ast_match({**ok, "arguments": {"base": 11, "height": 5}}, GT)  # wrong value
    assert not GK.ast_match({**ok, "arguments": {"base": True, "height": 5}}, GT)  # bool is not a number
    assert not GK.ast_match(None, GT)
    nested = [{"q": {"conditions": [[{"field": ["age"], "op": [">"]}]], "opts": [{"a": [1], "b": ["", 2]}]}}]
    assert GK.ast_match({"name": "q", "arguments": {"conditions": [{"field": "age", "op": ">"}], "opts": {"a": 1}}}, nested)
    assert not GK.ast_match({"name": "q", "arguments": {"conditions": [{"field": "age", "op": "<"}], "opts": {"a": 1}}}, nested)


def test_threshold_and_coverage():
    s = [0.99, 0.98, 0.97, 0.9, 0.8, 0.5]
    ok = [True, True, True, True, False, False]
    assert GK.choose_threshold(s, ok, 0.95, 1) == 0.9                         # keeps the 4 correct
    assert GK.choose_threshold(s, ok, 0.95, 5) is None                        # 5 kept can't reach 0.95
    assert GK.coverage_precision(s, ok, 0.9) == {"n": 6, "kept": 4, "coverage": 0.666667, "precision": 1.0}
    assert GK.choose_threshold([0.9, 0.9], [True, False], 0.95, 1) is None    # ties are kept together
    assert GK.span_scores([0.5, 0.25])["min_prob"] == 0.25
    assert GK.span_scores([])["min_prob"] == 0.0
    ids = [f"case-{i}" for i in range(400)]
    frac = sum(GK.is_calibration(i) for i in ids) / len(ids)
    assert 0.4 < frac < 0.6 and GK.is_calibration("case-7") == GK.is_calibration("case-7")


def test_pick_score_uses_calibration_only():
    cal = [{"scores": {"min_prob": p, "mean_logprob": -1.0}, "correct": c}
           for p, c in [(0.99, True)] * 40 + [(0.2, False)] * 5]
    kind, tau, info = GK.pick_score(cal, 0.95, 30)
    assert kind == "min_prob" and tau == 0.99 and info["min_prob"]["coverage"] > info["mean_logprob"]["coverage"]


def test_decision_span_and_scoring():
    assert GK.decision_span([1, 2, 3, 4, 5], True, 2) == 5
    assert GK.decision_span([1, 2, 3, 4, 5], False, 2) == 2
    cfg = ShnuConfig(vocab_size=50, n_layers=1, n_heads=2, d_model=16, block_size=16)
    torch.manual_seed(0)
    m = ShnuLM(cfg).eval()
    p = GK.score_reply(m, list(range(1, 16)), [5, 6, 7, 8], 4, "cpu")    # 19 tokens > block: truncated left
    assert len(p) == 4 and all(0 < x < 1 for x in p)
    with torch.no_grad():
        lg = m(torch.tensor([list(range(3, 16)) + [5, 6, 7]]))[0][0]
    assert abs(torch.softmax(lg[-1], -1)[8].item() - p[-1]) < 1e-5


def test_runner_smoke_keeps_weights(tmp_path, tok):
    t, tpath = tok
    R = load("run021", "scripts/run_exp021.py")
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=512)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 1}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    sft = tmp_path / "sft"
    sft.mkdir()
    nocall = [{"role": "system", "content": TC.system_prompt([{"name": "get_weather"}])},
              {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    rows = [{"id": f"g{i}", "source": "glaive", "messages": _tool_conv()} for i in range(3)] + \
           [{"id": f"n{i}", "source": "glaive", "messages": nocall} for i in range(3)]
    (sft / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    bf = tmp_path / "bfcl"
    (bf / "possible_answer").mkdir(parents=True)
    for cat, (qf, af) in R.CATS.items():
        r = dict(ROW, id=f"{cat}_0")
        (bf / qf).write_text(json.dumps(r) + "\n")
        if af:
            (bf / af).write_text(json.dumps({"id": f"{cat}_0", "ground_truth": GT}) + "\n")
    R.EXP["decoding"]["tool_max_new_tokens"] = 6
    out = tmp_path / "out"
    R.main(["--sft-ckpt", ck, "--tokenizer", tpath, "--sft", str(sft), "--bfcl", str(bf), "--out", str(out),
            "--device", "cpu", "--smoke"])
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before
    r = json.load(open(out / "exp021_result.json"))
    assert set(r["verdict"]) == {"G0", "G1", "G2", "PASS"} and r["verdict"]["G0"] is True
    assert r["accuracy_no_threshold"]["bfcl"]["irrelevance"]["n"] == 1
    assert r["accuracy_no_threshold"]["in_distribution"]["glaive_call"]["n"] == 3
    lines = (out / "exp021_cases.jsonl").read_text().splitlines()
    assert len(lines) == 9 and {"scores", "correct", "category"} <= set(json.loads(lines[0]))


def test_kernel_build(tmp_path):
    mkd = load("mkd21", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp021_kernel.py"), "f" * 40, "someone", "shnu-exp021",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('b["commit"]') < src.index('{REPO}/scripts/prepare_sft_exp016.py')
            < src.index('{REPO}/scripts/run_exp021.py'))
