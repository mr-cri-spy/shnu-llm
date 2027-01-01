"""EXP-030 APIGen hand-off, half: registration (only data.apigen.handoff_train changes vs EXP-029) and the kernel."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = json.load(open(os.path.join(ROOT, "configs", "exp030.json")))
E29 = json.load(open(os.path.join(ROOT, "configs", "exp029.json")))


def test_registration_halves_apigen_handoff():
    assert EXP["experiment"]["id"] == "EXP-030" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp029.json"
    for k in ("model", "train", "gates", "subject", "eval"):
        assert EXP[k] == E29[k], k
    a, b = dict(EXP["data"]["apigen"]), dict(E29["data"]["apigen"])
    assert a.pop("handoff_train") == 2500 and b.pop("handoff_train") == 5000
    a.pop("handoff_note"), b.pop("handoff_note")
    assert a == b and {k: v for k, v in EXP["data"].items() if k != "apigen"} == \
        {k: v for k, v in E29["data"].items() if k != "apigen"}
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_runner_reads_exp030_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp030.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.EXP['output']['file'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp030", "exp030_handoff.pt"]


def test_kernel_points_at_exp030_and_trains():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp030_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp030.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp030"' in src and "tests/test_exp030.py" in src and "tests/test_exp029.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and "--trained-ckpt" not in src and "EXP030 DONE" in src
