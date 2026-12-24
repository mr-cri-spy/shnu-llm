"""EXP-022 Handoff: registration, RoPE position interpolation, hand-off tag, ToolACE rewrite, hand-off and
distractor examples, BFCL leakage filter, gradient accumulation, data build smoke, runner smoke, kernel build."""
import copy
import hashlib
import json
import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM, build_rope_cache  # noqa: E402
from shnu_llm.sft import validate_messages  # noqa: E402
from test_exp016 import TEXTS, _tool_conv, load, tok  # noqa: E402,F401
from test_exp021 import GT, ROW  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp022.json")))

TA_SYS = ("You are an expert in composing functions.\nThe current time is 2026-10-06 04:41:58.Here is a list of "
          "functions in JSON format that you can invoke:\n" + json.dumps(
              [{"name": "Market Trends API", "description": "Latest market trends.",
                "parameters": {"type": "dict", "properties": {"trend_type": {"type": "string"}, "n": {"type": "int"}},
                               "required": ["trend_type"]}, "required": None},
               {"name": "SEC Filings", "description": "SEC filings for a company.",
                "parameters": {"type": "dict", "properties": {"identifier": {"type": "string"}}, "required": []},
                "required": None}]) + ". \nShould you decide to return the function call(s). \n")


def _ta_row(*turns, system=TA_SYS):
    return {"system": system, "conversations": [{"from": f, "value": v} for f, v in turns]}


def test_registration():
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    e16, e18, e21 = (json.load(open(os.path.join(ROOT, "configs", f"exp0{n}.json"))) for n in (16, 18, 21))
    assert EXP["data"]["tokenizer_sha256"] == e16["data"]["tokenizer_sha256"]
    assert EXP["eval"]["route_penalty"] == e18["settings"][0]["route_penalty"]
    assert EXP["eval"]["tool_max_new_tokens"] == e21["decoding"]["tool_max_new_tokens"]
    assert EXP["subject"]["required_version_tag"] == e21["subject"]["required_version_tag"] == "exp016-sft"
    assert (EXP["model"]["block_size"], EXP["model"]["rope_scale"]) == (1024, 2.0)
    g = EXP["gates"]
    assert (g["G1_simple_min"], g["G2_irrelevance_min"], g["G3_multiple_fit_min"], g["G3_multiple_acc_min"],
            g["G4_call_precision_min"], g["G5_exact_min"], g["G5_no_call_min"], g["G5_handoff_min"],
            g["G5_false_handoff_max"], g["G6_chat_repetition_max"], g["G6_bpb_forgetting_max"]) == \
        (0.35, 0.75, 0.90, 0.25, 0.75, 0.85, 0.88, 0.85, 0.05, 0.10593, 0.05)
    assert g["G6_chat_repetition_max"] == e16["gates"]["G4_chat_repetition_max"]
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "0.35", "0.75", "0.90", "0.25", "0.85", "0.88", "0.05", "0.10593",
              "<handoff/>", "ToolACE", "Apache-2.0", "not the official", "6ea57973"):
        assert x in doc, x


def test_rope_interpolation():
    c1, s1 = build_rope_cache(16, 8, 10000.0, "cpu", torch.float32)
    c2, s2 = build_rope_cache(32, 8, 10000.0, "cpu", torch.float32, scale=2.0)
    assert torch.allclose(c2[:, :, ::2], c1) and torch.allclose(s2[:, :, ::2], s1)   # p at scale 2 == p/2
    with pytest.raises(ValueError):
        build_rope_cache(4, 8, 10000.0, "cpu", torch.float32, scale=0)
    cfg = ShnuConfig(vocab_size=50, n_layers=1, n_heads=2, d_model=16, block_size=16)
    assert cfg.rope_scale == 1.0
    torch.manual_seed(0)
    m = ShnuLM(cfg).eval()
    x = torch.randint(0, 50, (1, 12))
    old = {k: v for k, v in cfg.__dict__.items() if k != "rope_scale"}          # a pre-EXP-022 config dict
    m_old = ShnuLM(ShnuConfig(**old)).eval()
    m_old.load_state_dict(m.state_dict())
    assert torch.equal(m(x)[0], m_old(x)[0])
    big = ShnuLM(ShnuConfig(**{**old, "block_size": 32, "rope_scale": 2.0})).eval()
    big.load_state_dict(m.state_dict())                                         # same weights, longer window
    y = big(torch.randint(0, 50, (1, 30)))[0]
    assert y.shape == (1, 30, 50) and torch.isfinite(y).all()
    gen = big.generate(torch.randint(0, 50, (1, 20)), 6, temperature=0, use_cache=True)
    assert gen.shape == (1, 26)


def test_llama_export_refuses_interpolation():
    from shnu_llm.llama_compat import llama_config
    cfg = ShnuConfig(vocab_size=50, n_layers=1, n_heads=2, d_model=16, block_size=16, rope_scale=2.0)
    with pytest.raises(ValueError):
        llama_config(cfg, 2, 3, 0)


def test_handoff_tag_and_routing():
    assert TC.is_handoff(" <handoff/>\n") and not TC.is_handoff("<handoff/> and more")
    assert TC.is_plain_route("<hand") and TC.is_plain_route("<handoff/>") and TC.is_plain_route("<tool_c")
    assert not TC.is_plain_route("Hello there") and not TC.is_plain_route("<ha")
    assert not TC.is_call(TC.HANDOFF) and TC.parse_call(TC.HANDOFF) is None
    assert TC.is_call_start("<tool_c") and not TC.is_call_start("<hand")          # EXP-018 rule unchanged


def test_toolace_calls_parse():
    names = ["Market Trends API", "SEC Filings", "Market"]
    p = H.parse_toolace_calls
    assert p('[Market Trends API(trend_type="X", n=3)]', names) == \
        [{"name": "Market Trends API", "arguments": {"trend_type": "X", "n": 3}}]
    assert len(p('[SEC Filings(identifier="A"), Market Trends API(trend_type="x")]', names)) == 2
    assert p("[SEC Filings()]", names) == [{"name": "SEC Filings", "arguments": {}}]
    assert p('[SEC Filings(identifier="a)b, c(")]', names)[0]["arguments"] == {"identifier": "a)b, c("}
    assert p('[SEC Filings(x=[1, {"a": true}], y=None, z=False)]', names)[0]["arguments"] == \
        {"x": [1, {"a": True}], "y": None, "z": False}
    for bad in ("[Unknown(x=1)]", "Sorry, none fits.", '[SEC Filings("AAPL")]', "[SEC Filings(x=1)", "[]",
                "[SEC Filings(x={1, 2})]", "[SEC Filings(x=1) junk]"):
        assert p(bad, names) is None, bad


def test_toolace_conversation_rewrite():
    row = _ta_row(("user", "Market trends in the US?"), ("assistant", '[Market Trends API(trend_type="MARKET_INDEXES")]'),
                  ("tool", '[{"name": "Market Trends API", "results": {"a": 1}}]'), ("assistant", "Here they are."),
                  ("user", "Filings for A and B?"),
                  ("assistant", '[SEC Filings(identifier="A"), SEC Filings(identifier="B")]'))
    msgs, st = H.toolace_conversation(row)
    assert st == "cut" and [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    tools = TC.tools_from_system(msgs[0]["content"])
    assert tools[0]["parameters"]["type"] == "object" and tools[0]["parameters"]["properties"]["n"]["type"] == "integer"
    assert "required" not in tools[0]                                          # function-level null dropped
    assert TC.parse_call(msgs[2]["content"]) == {"name": "Market Trends API", "arguments": {"trend_type": "MARKET_INDEXES"}}
    assert msgs[3]["content"] == '[{"name":"Market Trends API","results":{"a":1}}]'
    validate_messages(msgs)
    ok, st = H.toolace_conversation(_ta_row(("user", "Any news?"), ("assistant", "None of the functions can do that.")))
    assert st == "ok" and TC.is_call(ok[-1]["content"]) is False
    assert H.toolace_conversation(_ta_row(("user", "市场趋势"), ("assistant", "[SEC Filings()]")))[1] == "not_english"
    assert H.toolace_conversation(_ta_row(("user", "x"), ("assistant", "[SEC Filings()]"), system="no list"))[1] == "no_tools"
    assert H.toolace_conversation(_ta_row(("user", "x"), ("assistant", "[A(), B()]")))[1] == "nothing_kept"


def _conv(cid, tools, call):
    return {"id": cid, "source": "glaive", "messages": [
        {"role": "system", "content": TC.system_prompt(tools)}, {"role": "user", "content": "Please do it."},
        {"role": "assistant", "content": TC.format_call(call, {"a": 1})}]}


POOL = [{"name": f"pool_tool_{i}", "description": "d"} for i in range(10)]


def test_handoff_and_distractor_examples():
    one = _conv("c1", [{"name": "get_weather"}], "get_weather")
    h = H.handoff_example(one, POOL)
    assert h == H.handoff_example(one, POOL)                                  # deterministic
    tools = TC.tools_from_system(h["messages"][0]["content"])
    assert "get_weather" not in {t["name"] for t in tools} and 1 <= len(tools) <= 3
    assert h["messages"][-1] == {"role": "assistant", "content": TC.HANDOFF} and h["source"] == "glaive_handoff"
    two = _conv("c2", [{"name": "get_weather"}, {"name": "get_news"}], "get_news")
    assert [t["name"] for t in TC.tools_from_system(H.handoff_example(two, POOL)["messages"][0]["content"])] == ["get_weather"]
    d = H.distractor_example(two, POOL)
    names = [t["name"] for t in TC.tools_from_system(d["messages"][0]["content"])]
    assert 4 <= len(names) <= 8
    assert {"get_weather", "get_news"} <= set(names) and len(set(names)) == len(names) == d["n_tools"]
    assert TC.parse_call(d["messages"][-1]["content"]) == {"name": "get_news", "arguments": {"a": 1}}
    nocall = {"id": "n", "source": "glaive", "messages": one["messages"][:2] + [{"role": "assistant", "content": "Hi"}]}
    assert H.handoff_example(nocall, POOL) is None and H.distractor_example(nocall, POOL) is None
    assert H.handoff_example(one, []) is None


def test_leakage_filter_and_pool():
    bf = [ROW, {"id": "irrelevance_0", "question": [[{"role": "user", "content": "Tell me a  joke"}]],
                "function": [{"name": "get_stock-price"}]}]
    names, qs = H.leak_names(bf), H.leak_questions(bf)
    assert names == {"calculatetrianglearea", "getstockprice"} and "tell me a joke" in qs
    assert H.leaks(_conv("x", [{"name": "Calculate_Triangle_Area"}], "Calculate_Triangle_Area"), names, qs)
    q = _conv("y", [{"name": "f"}], "f")
    q["messages"][1]["content"] = "tell me a JOKE"
    assert H.leaks(q, names, qs) and not H.leaks(_conv("z", [{"name": "f"}], "f"), names, qs)
    pool = H.tool_pool([_conv("a", [{"name": "b"}, {"name": "get_stock_price"}], "b"), _conv("c", [{"name": "a"}], "a")],
                       banned=names)
    assert [t["name"] for t in pool] == ["a", "b"]


def test_accum_matches_full_batch():
    cfg = ShnuConfig(vocab_size=40, n_layers=1, n_heads=2, d_model=16, block_size=32)
    torch.manual_seed(1)
    m1 = ShnuLM(cfg)
    m2 = copy.deepcopy(m1)
    ex = [{"inp": [1, 2, 3, 4, 5][:n], "lab": [-100, 3, 4, 5, 6][:n]} for n in (3, 5, 4, 2)]
    kw = dict(jepa_lambda=0.0, jepa_k=0, epochs=1, batch=4, lr=1e-2, warmup=0, min_ratio=1.0, weight_decay=0.0,
              betas=(0.9, 0.95), clip=100.0, seed=0, pad_id=0, pred_id=0)
    l1 = sft_exp.train_arm(m1, ex, **kw)
    l2 = sft_exp.train_arm(m2, ex, accum=2, **kw)
    assert abs(l1["ce"][0] - l2["ce"][0]) < 1e-5
    p1 = torch.cat([p.detach().flatten() for p in m1.parameters()])
    p2 = torch.cat([p.detach().flatten() for p in m2.parameters()])
    assert ((p1 - p2).abs() > 1e-6).float().mean().item() < 1e-3                # same step (Adam sign noise aside)
    with pytest.raises(ValueError):
        sft_exp.train_arm(m2, ex, **{**kw, "jepa_lambda": 0.1}, accum=2)


def _bfcl_dir(tmp_path, R21):
    bf = tmp_path / "bfcl"
    (bf / "possible_answer").mkdir(parents=True)
    for cat, (qf, af) in R21.CATS.items():
        (bf / qf).write_text(json.dumps(dict(ROW, id=f"{cat}_0")) + "\n")
        if af:
            (bf / af).write_text(json.dumps({"id": f"{cat}_0", "ground_truth": GT}) + "\n")
    return bf


def test_data_build_smoke(tmp_path, tok):
    t, tpath = tok
    R21 = load("run021b", "scripts/run_exp021.py")
    bf = _bfcl_dir(tmp_path, R21)
    leak_sys = TA_SYS.replace("SEC Filings", "calculate_triangle_area")
    rows = [_ta_row(("user", f"Trends number {i}?"), ("assistant", f'[Market Trends API(trend_type="T{i}")]'))
            for i in range(12)]
    sys2 = TA_SYS.replace("Market Trends API", "Weather Now").replace("SEC Filings", "Joke Teller")
    rows += [_ta_row(("user", f"Weather {i}?"), ("assistant", f'[Weather Now(trend_type="W{i}")]'), system=sys2)
             for i in range(4)]
    rows += [_ta_row(("user", "Filings?"), ("assistant", '[SEC Filings(identifier="A"), SEC Filings(identifier="B")]')),
             _ta_row(("user", "市场"), ("assistant", "[SEC Filings()]")),
             _ta_row(("user", "Area?"), ("assistant", '[calculate_triangle_area(identifier="A")]'), system=leak_sys)]
    ta = tmp_path / "toolace.json"
    ta.write_text(json.dumps(rows))
    P = load("prep22", "scripts/prepare_sft_exp022.py")
    out = tmp_path / "sft"
    rc = P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(out), "--local-toolace", str(ta),
                 "--skip-exp016-sources", "--handoff-train", "2", "--distract-train", "2", "--val-cap", "1",
                 "--block-size", "4096"])
    assert rc == 0
    st = json.load(open(out / "stats.json"))
    assert st["sources"]["toolace"]["status"]["not_english"] == 1
    assert st["sources"]["toolace"]["status"]["nothing_kept"] == 1                 # the multi-call row
    assert st["leakage"]["train_leaking_after_filter"] == 0
    assert st["leakage"]["train_dropped"] + st["val"]["by_source"]["toolace"] >= 1  # the leaking row left train
    train = [json.loads(l) for l in open(out / "train.jsonl")]
    srcs = [r["source"] for r in train]
    assert srcs.count("toolace_handoff") == 2 and srcs.count("toolace_distract") == 2
    assert all(not H.leaks(r, H.leak_names([ROW]), set()) for r in train)
    ho = next(r for r in train if r["source"] == "toolace_handoff")
    assert ho["messages"][-1]["content"] == TC.HANDOFF
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([_ta_row(("user", "x"), ("assistant", "[A(), B()]"))] * 3))
    assert P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(tmp_path / "s2"), "--local-toolace",
                   str(bad), "--skip-exp016-sources"]) == 4                     # keep rate too low: stop


def test_runner_smoke(tmp_path, tok):
    t, tpath = tok
    R21 = load("run021c", "scripts/run_exp021.py")
    R = load("run022", "scripts/run_exp022.py")
    cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=512)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": dict(cfg.__dict__, version="exp016-sft"), "step": 1}, ck)
    before = hashlib.sha256(open(ck, "rb").read()).hexdigest()
    fw = tmp_path / "fw"
    w = {s: SH.ShardWriter(str(fw), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": x} for i, x in enumerate(TEXTS)],
                          lambda ts: [e.ids for e in t.encode_batch(ts)], t.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(fw), {s: w[s].close() for s in w}, t.token_to_id("<eos>"), {})
    bf = _bfcl_dir(tmp_path, R21)
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    nocall = [{"role": "system", "content": TC.system_prompt([{"name": "get_weather"}])},
              {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    g = {"id": "g0", "source": "glaive", "messages": _tool_conv()}
    rows = [{"id": f"c{i}", "source": "oasst1", "messages": chat} for i in range(3)] + [g] + \
           [{"id": "n0", "source": "glaive", "messages": nocall},
            {**H.handoff_example(g, POOL), "n_tokens": 1}, {**H.distractor_example(g, POOL), "n_tokens": 1}]
    for sp in ("train", "val"):
        (sft / f"{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (sft / "stats.json").write_text(json.dumps({"leakage": {"train_leaking_after_filter": 0}}))
    R.EXP["eval"]["tool_max_new_tokens"] = 6
    out = tmp_path / "out"
    R.main(["--sft-ckpt", ck, "--tokenizer", tpath, "--sft", str(sft), "--bfcl", str(bf), "--fineweb", str(fw),
            "--out", str(out), "--windows", "2", "--window-tokens", "32", "--device", "cpu", "--baseline", "--smoke"])
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == before          # subject untouched
    r = json.load(open(out / "exp022_result.json"))
    assert set(r["verdict"]) == {"G0", "G1", "G2", "G3", "G4", "G5", "G6", "PASS", "numbers"}
    assert r["integrity"]["steps_done"] == r["integrity"]["steps_planned"] > 0 and r["integrity"]["subject_unchanged"]
    assert set(r["bfcl"]["by_category"]) == {"simple_python", "multiple", "irrelevance"}
    assert {"glaive_call", "glaive_no_call", "handoff", "distract"} <= set(r["held_out"]["by_category"])
    assert r["baseline_exp016_512"]["call_precision"]["calls"] >= 0 and r["chat"]["n"] == 3
    ck2 = torch.load(out / "exp022_handoff.pt", map_location="cpu", weights_only=False)
    assert ck2["config"]["version"] == "exp022-handoff" and ck2["config"]["block_size"] == 1024
    assert ck2["config"]["rope_scale"] == 2.0 and ck2["exp022"]["subject_sha256"] == before
    lines = (out / "exp022_cases.jsonl").read_text().splitlines()
    assert {"handoff", "is_call", "correct", "scores", "prompt_tokens"} <= set(json.loads(lines[0]))


def test_verdict_rules():
    R = load("run022v", "scripts/run_exp022.py")
    cat = lambda n, acc, ho=0.0, sk=0: {"n": n, "skipped": sk, "accuracy": acc, "call_rate": 0.0, "handoff_rate": ho}  # noqa: E731
    r = {"integrity": {"subject_unchanged": True, "bfcl_files_ok": True, "leaking_train_rows": 0, "steps_done": 5,
                       "steps_planned": 5, "all_losses_finite": True, "toolace_keep_ok": True},
         "bfcl": {"by_category": {"simple_python": cat(377, 0.40), "multiple": cat(185, 0.30, sk=15),
                                  "irrelevance": cat(240, 0.80)}, "call_precision": {"precision": 0.78}},
         "held_out": {"by_category": {"glaive_call": cat(600, 0.88, 0.02), "toolace_call": cat(200, 0.84, 0.03),
                                      "glaive_no_call": cat(700, 0.90), "handoff": cat(400, 0.86)}},
         "chat": {"mean_repeated_ngram_frac": 0.08}, "fineweb_bpb_512": {"exp016": 1.10, "exp022": 1.14}}
    v = R.verdict(r)
    assert v["PASS"] and v["numbers"]["multiple_fit"] == 0.925 and abs(v["numbers"]["held_out_exact"] - 0.87) < 1e-9
    r2 = copy.deepcopy(r)
    r2["bfcl"]["by_category"]["multiple"] = cat(170, 0.30, sk=30)                 # 0.85 fit < 0.90
    assert not R.verdict(r2)["G3"]
    r3 = copy.deepcopy(r)
    r3["held_out"]["by_category"]["glaive_call"]["handoff_rate"] = 0.09            # too many false hand-offs
    assert not R.verdict(r3)["G5"]
    r4 = copy.deepcopy(r)
    r4["fineweb_bpb_512"]["exp022"] = 1.16
    assert not R.verdict(r4)["G6"] and not R.verdict(r4)["PASS"]


def test_kernel_build(tmp_path):
    mkd = load("mkd22", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp022_kernel.py"), "e" * 40, "someone", "shnu-exp022",
              str(tmp_path / "k"))
    src = open(tmp_path / "k" / "kernel.py").read()
    assert "@@" not in src
    assert (src.index('"-m", "pytest"') < src.index('B["commit"]') < src.index('{REPO}/scripts/prepare_sft_exp022.py')
            < src.index('{REPO}/scripts/run_exp022.py'))
    assert '"--baseline"' in src
