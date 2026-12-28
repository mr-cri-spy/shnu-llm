"""EXP-032 LoRA fine-tune of the open model: sampling, batching, schedule, and a CPU smoke run (tiny Qwen2)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from test_exp016 import _tool_conv, load, tok  # noqa: E402,F401
from test_exp022 import POOL, _bfcl_dir  # noqa: E402
from test_exp031 import TEMPLATE  # noqa: E402
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402


def test_sample_batches_schedule():
    R = load("run032u", "scripts/run_exp032.py")
    rows = [{"id": f"r{i}"} for i in range(50)]
    s = R.sample(rows, 10)
    assert len(s) == 10 and s == R.sample(list(reversed(rows)), 10)
    exs = [{"inp": [0] * n} for n in range(1, 21)]
    bs = R.batches(exs, 4, 0)
    assert sorted(i for b in bs for i in b) == list(range(20)) and bs == R.batches(exs, 4, 0)
    assert all(max(len(exs[i]["inp"]) for i in b) - min(len(exs[i]["inp"]) for i in b) <= 3 for b in bs)
    assert R.lr_at(0, 100, 1.0, 10, 0.1) == 0.1 and abs(R.lr_at(99, 100, 1.0, 10, 0.1) - 0.1) < 1e-3


def test_runner_smoke(tmp_path, tok):
    tr = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    import torch
    t, tpath = tok
    ht = tr.PreTrainedTokenizerFast(tokenizer_file=tpath, eos_token="<eos>", pad_token="<pad>", bos_token="<bos>")
    ht.chat_template = TEMPLATE
    md = tmp_path / "tiny"
    ht.save_pretrained(md)
    cfg = tr.Qwen2Config(vocab_size=len(ht), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=8192,
                         eos_token_id=ht.eos_token_id, pad_token_id=ht.pad_token_id)
    torch.manual_seed(0)
    tr.Qwen2ForCausalLM(cfg).save_pretrained(md)
    R21 = load("run021f", "scripts/run_exp021.py")
    R = load("run032", "scripts/run_exp032.py")
    bf = _bfcl_dir(tmp_path, R21)
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    g = {"id": "g0", "source": "glaive", "messages": _tool_conv()}
    rows = [{"id": f"c{i}", "source": "oasst1", "messages": chat} for i in range(3)] + [g] + \
           [{**H.handoff_example(g, POOL), "n_tokens": 1}, {**H.distractor_example(g, POOL), "n_tokens": 1}]
    for sp in ("train", "val"):
        (sft / f"{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    for k in ("tool_max_new_tokens", "chat_max_new_tokens"):
        R.EXP["eval"][k] = 4
    R.EXP["train"].update(batch=2, accum=2, warmup_steps=1)
    out = tmp_path / "out"
    R.main(["--sft", str(sft), "--bfcl", str(bf), "--out", str(out), "--model", str(md), "--device", "cpu",
            "--limit", "6", "--smoke"])
    r = json.load(open(out / "exp032_result.json"))
    assert r["train"]["steps_done"] == r["train"]["steps_planned"] > 0 and r["train"]["all_losses_finite"]
    assert r["train"]["examples"] > 0 and set(r["train"]["by_source"]) <= {"oasst1", "glaive", "glaive_handoff",
                                                                            "glaive_distract"}
    assert os.path.isdir(out / "adapter") and set(r["verdict"]) >= {"G0", "PASS"}
    assert TC.HANDOFF  # format constant still exported


def test_registration_and_kernel():
    E = json.load(open(os.path.join(ROOT, "configs", "exp032.json")))
    E31 = json.load(open(os.path.join(ROOT, "configs", "exp031.json")))
    assert E["experiment"]["id"] == "EXP-032" and E["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert E["model"] == E31["model"] and E["eval"] == E31["eval"]
    assert {k: v for k, v in E["gates"].items() if k != "G0"} == {k: v for k, v in E31["gates"].items() if k != "G0"}
    assert E["train"]["conversations"] == 24000 and E["lora"]["r"] == 16
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "24,000", "LoRA", "<handoff/>", "EXP-033", "Kiran's yes"):
        assert x in doc, x
    src = open(os.path.join(ROOT, "scripts/kaggle/exp032_kernel.py")).read()
    assert 'OUT = "/kaggle/working/exp032"' in src and "scripts/run_exp032.py" in src and "EXP032 DONE" in src
    assert "tests/test_exp032.py" in src and 'COMMIT = "@@COMMIT@@"' in src
