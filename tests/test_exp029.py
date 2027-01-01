"""EXP-029 APIGen hand-off: registration (only data.apigen.handoff_train changes vs EXP-028), the build adding
hand-off rows made from the APIGen calls, and the kernel."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import toolcall as TC  # noqa: E402
from test_exp016 import load, tok  # noqa: E402,F401
from test_exp022 import _bfcl_dir, _ta_row  # noqa: E402
from test_exp028 import XLAM  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp029.json")))
E28 = json.load(open(os.path.join(ROOT, "configs", "exp028.json")))


def test_registration_changes_only_apigen_handoff():
    assert EXP["experiment"]["id"] == "EXP-029" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp028.json"
    for k in ("model", "train", "gates", "subject", "eval"):
        assert EXP[k] == E28[k], k
    a, b = dict(EXP["data"]["apigen"]), dict(E28["data"]["apigen"])
    assert a.pop("handoff_train") == 5000 and "handoff_train" not in b
    a.pop("handoff_note")
    assert a == b and {k: v for k, v in EXP["data"].items() if k != "apigen"} == \
        {k: v for k, v in E28["data"].items() if k != "apigen"}
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_data_build_adds_apigen_handoff(tmp_path, tok, monkeypatch):
    t, tpath = tok
    monkeypatch.setenv("SHNU_EXP_CONFIG", "configs/exp029.json")
    R21 = load("run021h", "scripts/run_exp021.py")
    bf = _bfcl_dir(tmp_path, R21)
    rows = [_ta_row(("user", f"Trends {i}?"), ("assistant", f'[Market Trends API(trend_type="T{i}")]')) for i in range(6)]
    ta = tmp_path / "toolace.json"
    ta.write_text(json.dumps(rows))
    ag = tmp_path / "apigen.jsonl"
    with open(ag, "w") as f:
        for i in range(8):
            f.write(json.dumps({"query": f"Peers of stock {i}?", "tools": XLAM,
                                "answers": json.dumps([{"name": "peers", "arguments": {"symbol": f"S{i}"}}])}) + "\n")
    P = load("prep29", "scripts/prepare_sft_exp022.py")
    P.EXP["data"] = dict(P.EXP["data"], toolace_min_converted=6)
    P.APIGEN = dict(P.APIGEN, candidates=8, train=6, handoff_train=3)
    out = tmp_path / "sft"
    rc = P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(out), "--local-toolace", str(ta),
                 "--local-apigen", str(ag), "--skip-exp016-sources", "--handoff-train", "1", "--distract-train", "1",
                 "--val-cap", "1", "--block-size", "4096"])
    assert rc == 0
    st = json.load(open(out / "stats.json"))
    assert st["train"]["by_source"]["apigen"] == 6 and st["train"]["by_source"]["apigen_handoff"] == 3
    assert st["val"]["by_source"]["apigen_handoff"] == 0
    rows = [json.loads(l) for l in open(out / "train.jsonl")]
    ho = [r for r in rows if r["source"] == "apigen_handoff"]
    assert all(r["messages"][-1]["content"] == TC.HANDOFF for r in ho)
    assert all("peers" not in [x["name"] for x in TC.tools_from_system(r["messages"][0]["content"])] for r in ho)
    P.APIGEN = dict(P.APIGEN, handoff_train=7)
    assert P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(tmp_path / "s2"), "--local-toolace", str(ta),
                   "--local-apigen", str(ag), "--skip-exp016-sources", "--block-size", "4096"]) == 7


def test_runner_reads_exp029_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp029.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.EXP['output']['file'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp029", "exp029_handoff.pt"]


def test_kernel_points_at_exp029_and_trains():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp029_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp029.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp029"' in src and "tests/test_exp029.py" in src and "tests/test_exp028.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and "--trained-ckpt" not in src and "EXP029 DONE" in src
