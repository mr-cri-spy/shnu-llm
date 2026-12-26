"""EXP-023 Handoff rerun: registration, the split first-answer status, the new ToolACE data check, the build and
run scripts reading configs/exp023.json through SHNU_EXP_CONFIG, and the kernel."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
from shnu_llm import handoff as H  # noqa: E402
from test_exp016 import load, tok  # noqa: E402,F401
from test_exp022 import TA_SYS, _bfcl_dir, _ta_row  # noqa: E402
from test_exp021 import ROW  # noqa: E402,F401

EXP = json.load(open(os.path.join(ROOT, "configs", "exp023.json")))
E22 = json.load(open(os.path.join(ROOT, "configs", "exp022.json")))


def test_registration_changes_only_the_toolace_check():
    assert EXP["experiment"]["id"] == "EXP-023" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp022.json"
    for k in ("model", "train", "eval"):
        assert EXP[k] == E22[k], k
    assert {k: v for k, v in EXP["gates"].items() if k != "G0"} == {k: v for k, v in E22["gates"].items() if k != "G0"}
    d, d22 = dict(EXP["data"]), dict(E22["data"])
    assert "toolace_min_keep_rate" not in d
    assert d.pop("toolace_max_unparsed_first_rate") == 0.05 and d.pop("toolace_min_converted") == 5000
    d.pop("toolace_check_note")
    d22.pop("toolace_min_keep_rate")
    assert d == d22
    assert EXP["output"]["file"] == "exp023_handoff.pt" and EXP["output"]["version_tag"] == "exp023-handoff"
    doc = open(os.path.join(ROOT, EXP["experiment"]["registration"])).read()
    assert "0.05" in doc and "5000" in doc


def test_first_answer_status_detail():
    multi = _ta_row(("user", "x"), ("assistant", "[SEC Filings(identifier=\"A\"), SEC Filings(identifier=\"B\")]"))
    bad = _ta_row(("user", "x"), ("assistant", "[SEC Filings(identifier=A B)]"))
    assert H.toolace_conversation(multi)[1] == "nothing_kept"                       # EXP-022 behaviour kept
    assert H.toolace_conversation(bad)[1] == "nothing_kept"
    assert H.toolace_conversation(multi, detail=True) == (None, "first_multi")
    assert H.toolace_conversation(bad, detail=True) == (None, "first_unparsed")
    later = _ta_row(("user", "x"), ("assistant", "[SEC Filings(identifier=\"A\")]"), ("tool", "{}"),
                    ("assistant", "done"), ("user", "y"), ("assistant", "[SEC Filings(), SEC Filings()]"))
    msgs, st = H.toolace_conversation(later, detail=True)
    assert st == "cut" and msgs[-1]["content"] == "done"


def test_toolace_check_rules(monkeypatch):
    monkeypatch.setenv("SHNU_EXP_CONFIG", "configs/exp023.json")
    P = load("prep23a", "scripts/prepare_sft_exp022.py")
    assert P.DETAIL and P.EXP["experiment"]["id"] == "EXP-023"
    ok = {"converted": 6413, "unparsed_first_rate": 0.04, "keep_rate": 0.568}
    assert P.toolace_ok(ok, P.EXP["data"])[0]                                   # EXP-022's numbers would pass
    assert not P.toolace_ok(dict(ok, unparsed_first_rate=0.06), P.EXP["data"])[0]
    assert not P.toolace_ok(dict(ok, converted=4999), P.EXP["data"])[0]
    assert not P.toolace_ok({"converted": 6413}, P.EXP["data"])[0]               # no detail counted: fail closed
    monkeypatch.delenv("SHNU_EXP_CONFIG")
    P22 = load("prep22x", "scripts/prepare_sft_exp022.py")
    assert not P22.DETAIL and not P22.toolace_ok(ok, P22.EXP["data"])[0]         # EXP-022 rule unchanged


def test_data_build_uses_exp023_check(tmp_path, tok, monkeypatch):
    t, tpath = tok
    monkeypatch.setenv("SHNU_EXP_CONFIG", "configs/exp023.json")
    R21 = load("run021e", "scripts/run_exp021.py")
    bf = _bfcl_dir(tmp_path, R21)
    rows = [_ta_row(("user", f"Trends {i}?"), ("assistant", f'[Market Trends API(trend_type="T{i}")]')) for i in range(6)]
    rows += [_ta_row(("user", f"Two {i}?"), ("assistant", '[SEC Filings(identifier="A"), SEC Filings(identifier="B")]'))
             for i in range(6)]                                                  # keep rate 0.5: EXP-022 would stop
    ta = tmp_path / "toolace.json"
    ta.write_text(json.dumps(rows))
    P = load("prep23b", "scripts/prepare_sft_exp022.py")
    P.EXP["data"] = dict(P.EXP["data"], toolace_min_converted=6)                  # tiny fixture
    out = tmp_path / "sft"
    rc = P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(out), "--local-toolace", str(ta),
                 "--skip-exp016-sources", "--handoff-train", "1", "--distract-train", "1", "--val-cap", "1",
                 "--block-size", "4096"])
    assert rc == 0
    st = json.load(open(out / "stats.json"))["sources"]["toolace"]
    assert st["status"]["first_multi"] == 6 and st["unparsed_first_rate"] == 0.0 and st["keep_rate"] == 0.5
    rows += [_ta_row(("user", f"Bad {i}?"), ("assistant", "[SEC Filings(identifier=A B)]")) for i in range(2)]
    ta.write_text(json.dumps(rows))                                              # 2 of 14 unparsed > 0.05
    assert P.main(["--tokenizer", tpath, "--bfcl", str(bf), "--out", str(tmp_path / "s2"), "--local-toolace",
                   str(ta), "--skip-exp016-sources"]) == 4


def test_runner_reads_exp023_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp023.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.EXP['experiment']['id'], R.EXP['output']['file'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp023", "EXP-023", "exp023_handoff.pt"]


def test_kernel_points_at_exp023():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp023_kernel.py")).read()
    assert "os.environ[\"SHNU_EXP_CONFIG\"] =" not in src                       # never set for the whole process
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp023.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert src.index("env=TEST_ENV") < src.index("prepare_sft_exp022.py") < src.index("run_exp022.py")
    assert 'OUT = "/kaggle/working/exp023"' in src and "tests/test_exp023.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src
