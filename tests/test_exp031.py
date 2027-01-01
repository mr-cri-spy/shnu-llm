"""EXP-031 open-model baseline: registration, verdict rules, the kernel, and a CPU smoke run with a tiny
random Qwen2 model (skipped where transformers is not installed)."""
import copy
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from test_exp016 import _tool_conv, load, tok  # noqa: E402,F401
from test_exp022 import POOL, _bfcl_dir  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp031.json")))
E30 = json.load(open(os.path.join(ROOT, "configs", "exp030.json")))


def test_registration():
    assert EXP["experiment"]["id"] == "EXP-031" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert EXP["model"]["repo"] == "Qwen/Qwen2.5-0.5B-Instruct" and EXP["model"]["license"] == "apache-2.0"
    assert EXP["data"]["train"].startswith("none")
    for k in ("G1_simple_min", "G2_irrelevance_min", "G3_multiple_fit_min", "G3_multiple_acc_min",
              "G4_call_precision_min", "G5_exact_min", "G5_no_call_min", "G5_handoff_min", "G5_false_handoff_max",
              "G6_chat_repetition_max"):
        assert EXP["gates"][k] == E30["gates"][k], k
    assert "G6_bpb_forgetting_max" not in EXP["gates"]
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "Qwen2.5-0.5B-Instruct", "Apache-2.0", "<handoff/>", "4,096", "EXP-032"):
        assert x in doc, x


def test_verdict_rules():
    R = load("run031v", "scripts/run_exp031.py")
    cat = lambda n, acc, ho=0.0, sk=0: {"n": n, "skipped": sk, "accuracy": acc, "call_rate": 0.0, "handoff_rate": ho}  # noqa: E731
    r = {"integrity": {"bfcl_files_ok": True, "model_revision": "abc", "cases_scored": 10},
         "bfcl": {"by_category": {"simple_python": cat(400, 0.6), "multiple": cat(200, 0.5),
                                  "irrelevance": cat(240, 0.8)}, "call_precision": {"precision": 0.8}},
         "held_out": {"by_category": {"glaive_call": cat(748, 0.9, 0.01), "toolace_call": cat(74, 0.8, 0.0),
                                      "glaive_no_call": cat(792, 0.9), "handoff": cat(391, 0.9)}},
         "chat": {"mean_repeated_ngram_frac": 0.05}}
    v = R.verdict(r)
    assert v["PASS"] and v["numbers"]["multiple_fit"] == 1.0
    for path, val, gate in ((("integrity", "model_revision"), None, "G0"),
                            (("bfcl", "by_category", "irrelevance", "accuracy"), 0.7, "G2"),
                            (("chat", "mean_repeated_ngram_frac"), 0.2, "G6"),
                            (("held_out", "by_category", "glaive_call", "handoff_rate"), 0.2, "G5")):
        r2 = copy.deepcopy(r)
        d = r2
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = val
        v2 = R.verdict(r2)
        assert not v2[gate] and not v2["PASS"], gate


def test_kernel_runs_exp031_without_training():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp031_kernel.py")).read()
    assert 'COMMIT = "@@COMMIT@@"' in src and 'OUT = "/kaggle/working/exp031"' in src
    assert "scripts/run_exp031.py" in src and "run_exp022.py" not in src and "EXP031 DONE" in src
    assert "tests/test_exp031.py" in src and "tests/test_open_model.py" in src
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp030.json")' in src
    assert "exp016_sft.pt" not in src.split('"""', 2)[2]          # no SHNU checkpoint needed


TEMPLATE = ("{% if tools %}TOOLS {{ tools | tojson }}\n{% endif %}{% for m in messages %}{{ m.role }}: "
            "{{ m.content }}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}\n{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}")


def test_runner_smoke(tmp_path, tok):
    tr = pytest.importorskip("transformers")
    t, tpath = tok
    ht = tr.PreTrainedTokenizerFast(tokenizer_file=tpath, eos_token="<eos>", pad_token="<pad>", bos_token="<bos>")
    ht.chat_template = TEMPLATE
    md = tmp_path / "tiny"
    ht.save_pretrained(md)
    cfg = tr.Qwen2Config(vocab_size=len(ht), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=8192,
                         eos_token_id=ht.eos_token_id, pad_token_id=ht.pad_token_id)
    import torch
    torch.manual_seed(0)
    tr.Qwen2ForCausalLM(cfg).save_pretrained(md)
    R21 = load("run021e", "scripts/run_exp021.py")
    R = load("run031", "scripts/run_exp031.py")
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
    (sft / "val.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    R.EXP["eval"]["tool_max_new_tokens"] = 6
    R.EXP["eval"]["chat_max_new_tokens"] = 6
    out = tmp_path / "out"
    R.main(["--sft", str(sft), "--bfcl", str(bf), "--out", str(out), "--model", str(md), "--device", "cpu",
            "--limit", "5", "--smoke"])
    r = json.load(open(out / "exp031_result.json"))
    assert set(r["verdict"]) == {"G0", "G1", "G2", "G3", "G4", "G5", "G6", "PASS", "numbers"}
    assert set(r["bfcl"]["by_category"]) == {"simple_python", "multiple", "irrelevance"}
    assert {"glaive_call", "glaive_no_call", "handoff", "distract"} <= set(r["held_out"]["by_category"])
    assert r["chat"]["n"] == 3 and r["integrity"]["cases_scored"] > 0
    row = json.loads((out / "exp031_cases.jsonl").read_text().splitlines()[0])
    assert {"reply", "raw_reply", "correct", "error", "is_call", "handoff"} <= set(row)
