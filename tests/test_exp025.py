"""EXP-025 Guided calls: registration (only the call decoding changes vs EXP-023), the JSON value scanner, the
schema-guided decoder on a fake model, the runner reusing a trained checkpoint, and the kernel."""
import hashlib
import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import guided as GD  # noqa: E402
from shnu_llm import handoff as H  # noqa: E402
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.sft import render_prompt  # noqa: E402
from test_exp016 import TEXTS, _tool_conv, load, tok  # noqa: E402,F401
from test_exp022 import POOL, _bfcl_dir  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp025.json")))
E23 = json.load(open(os.path.join(ROOT, "configs", "exp023.json")))

TOOLS = [{"name": "get_weather", "description": "Weather now",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                          "unit": {"type": "string", "enum": ["c", "f"]},
                                                          "alerts": {"type": "boolean"}},
                         "required": ["city", "days"]}},
         {"name": "get_time", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}]


def test_registration_changes_only_call_decoding():
    assert EXP["experiment"]["id"] == "EXP-025" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp023.json"
    for k in ("model", "data", "train"):
        assert EXP[k] == E23[k], k
    assert {k: v for k, v in EXP["eval"].items() if not k.startswith("call_decoding")} == E23["eval"]
    assert EXP["eval"]["call_decoding"] == "guided" and "call_decoding" not in E23["eval"]
    assert {k: v for k, v in EXP["gates"].items() if k != "reported_not_gated"} == \
        {k: v for k, v in E23["gates"].items() if k != "reported_not_gated"}
    assert EXP["trained"]["required_version_tag"] == E23["output"]["version_tag"] == "exp023-handoff"
    assert EXP["output"]["file"] == "exp025_handoff.pt"
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_value_end():
    assert GD.value_end(' "Pune", "x"') == 7
    assert GD.value_end(' "Pu\\"ne"}') == 9
    assert GD.value_end(' "Pun') is None
    assert GD.value_end(" 12") is None and GD.value_end(" 12,") == 3 and GD.value_end(" 1.5e3}") == 6
    assert GD.value_end(" 01,") == -1 and GD.value_end(" x") == -1
    assert GD.value_end(" [1, \"]\", {\"a\": 2}]}") == 19 and GD.value_end(" [1, 2") is None
    assert GD.value_end(" tr") is None and GD.value_end(" true}") == 5 and GD.value_end(" null") == 5
    assert GD.value_end(" {\"a\": }}") == -1


def test_schema_of():
    s = GD.schema_of(TOOLS[0])
    assert list(s["properties"]) == ["city", "days", "unit", "alerts"] and s["required"] == ["city", "days"]
    assert GD.schema_of({"name": "x"}) == {"properties": {}, "required": []}
    assert GD.schema_of({"name": "x", "parameters": {"properties": {"a": {}}, "required": ["a", "zz"]}})["required"] == ["a"]


class _Fake(torch.nn.Module):
    """Logits that prefer fixed tokens everywhere: '"' most, then ',', then '7'. A string closes at once, a
    number reads 7 and stops at ','."""

    def __init__(self, t):
        super().__init__()
        self.cfg = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=16, block_size=1024)
        self.bias = torch.zeros(t.get_vocab_size())
        for s, v in (('"', 3.0), (",", 2.0), ("7", 1.0)):
            ids = t.encode(s).ids
            assert len(ids) == 1, s
            self.bias[ids[0]] = v

    def forward(self, x):
        return (self.bias.expand(x.size(0), x.size(1), -1).clone(),)


def test_guided_call_follows_schema(tok):
    t, _ = tok
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "Weather in Pune?"}]
    prompt = [t.token_to_id("<bos>")] + t.encode(render_prompt(msgs)).ids
    g = GD.GuidedDecoder(_Fake(t), t, "cpu", 200)
    text = g.call(prompt, TOOLS)
    call = TC.parse_call(text)
    assert call is not None, text
    assert call["name"] in {"get_weather", "get_time"}
    if call["name"] == "get_weather":
        assert {"city", "days"} <= set(call["arguments"])                    # required before close
        assert call["arguments"]["days"] == 7 and call["arguments"]["city"] == ""
        assert call["arguments"].get("unit", "c") in ("c", "f")
        assert isinstance(call["arguments"].get("alerts", True), bool)
    assert set(call["arguments"]) <= set(GD.schema_of(TOOLS[[x["name"] for x in TOOLS].index(call["name"])])["properties"])


def test_guided_budget_leaves_call_unclosed(tok):
    t, _ = tok
    msgs = [{"role": "system", "content": TC.system_prompt(TOOLS)}, {"role": "user", "content": "Weather?"}]
    prompt = [t.token_to_id("<bos>")] + t.encode(render_prompt(msgs)).ids
    text = GD.GuidedDecoder(_Fake(t), t, "cpu", 8).call(prompt, TOOLS)
    assert TC.is_call(text) and TC.CLOSE not in text


def test_runner_reuses_trained_checkpoint(tmp_path, tok):
    t, tpath = tok
    R21 = load("run021g", "scripts/run_exp021.py")
    base = ShnuConfig(vocab_size=t.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=512)
    torch.manual_seed(0)
    ck = str(tmp_path / "exp016_sft.pt")
    torch.save({"model": ShnuLM(base).state_dict(), "config": dict(base.__dict__, version="exp016-sft"), "step": 1}, ck)
    big = ShnuConfig(**dict(base.__dict__, block_size=1024, rope_scale=2.0))
    tr = str(tmp_path / "exp023_handoff.pt")
    torch.save({"model": ShnuLM(big).state_dict(), "config": dict(big.__dict__, version="exp023-handoff"), "step": 3}, tr)
    tr_sha = hashlib.sha256(open(tr, "rb").read()).hexdigest()
    fw = tmp_path / "fw"
    w = {s: SH.ShardWriter(str(fw), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": x} for i, x in enumerate(TEXTS)],
                          lambda ts: [e.ids for e in t.encode_batch(ts)], t.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(fw), {s: w[s].close() for s in w}, t.token_to_id("<eos>"), {})
    bf = _bfcl_dir(tmp_path, R21)
    sft = tmp_path / "sft"
    sft.mkdir()
    chat = [{"role": "user", "content": "Hello there"}, {"role": "assistant", "content": "How can I help you?"}]
    g = {"id": "g0", "source": "glaive", "messages": _tool_conv()}
    rows = [{"id": f"c{i}", "source": "oasst1", "messages": chat} for i in range(2)] + [g] + \
           [{**H.handoff_example(g, POOL), "n_tokens": 1}, {**H.distractor_example(g, POOL), "n_tokens": 1}]
    for sp in ("train", "val"):
        (sft / f"{sp}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (sft / "stats.json").write_text(json.dumps({"leakage": {"train_leaking_after_filter": 0}}))
    out = tmp_path / "out"
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp025.json")
    p = subprocess.run([sys.executable, "scripts/run_exp022.py", "--sft-ckpt", ck, "--tokenizer", tpath,
                        "--sft", str(sft), "--bfcl", str(bf), "--fineweb", str(fw), "--out", str(out),
                        "--windows", "2", "--window-tokens", "32", "--device", "cpu", "--smoke",
                        "--trained-ckpt", tr], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    assert hashlib.sha256(open(tr, "rb").read()).hexdigest() == tr_sha            # read only
    assert not (out / "exp025_handoff.pt").exists()                               # no training, nothing saved
    r = json.load(open(out / "exp025_result.json"))
    assert r["experiment"] == "EXP-025" and r["trained"]["sha256"] == tr_sha and r["trained"]["step"] == 3
    assert r["integrity"]["subject_unchanged"] and r["integrity"]["steps_done"] == r["integrity"]["steps_planned"] == 3
    assert set(r["plain_decoding"]["bfcl"]["by_category"]) == set(r["bfcl"]["by_category"])
    rows = [json.loads(x) for x in (out / "exp025_cases.jsonl").read_text().splitlines()]
    assert all({"plain_reply", "plain_correct", "plain_error"} <= set(x) for x in rows)
    assert "PLAIN {" in p.stdout and "VERDICT {" in p.stdout


def test_trained_ckpt_needs_registration(tmp_path):
    p = subprocess.run([sys.executable, "scripts/run_exp022.py", "--sft-ckpt", "x", "--tokenizer", "x", "--sft", "x",
                        "--bfcl", "x", "--fineweb", "x", "--out", str(tmp_path), "--trained-ckpt", "y"],
                       cwd=ROOT, env={k: v for k, v in os.environ.items() if k != "SHNU_EXP_CONFIG"},
                       capture_output=True, text=True)
    assert p.returncode != 0 and "registered 'trained'" in p.stderr


def test_kernel_points_at_exp025():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp025_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp025.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert src.index("env=TEST_ENV") < src.index("prepare_sft_exp022.py") < src.index("run_exp022.py")
    assert 'OUT = "/kaggle/working/exp025"' in src and "tests/test_exp025.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and '"--trained-ckpt"' in src and '"--baseline"' not in src
