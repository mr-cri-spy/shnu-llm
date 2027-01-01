"""EXP-027 Tool names by mean: registration (only the name scoring changes vs EXP-026; prefix_cache is
implementation only) and the kernel."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = json.load(open(os.path.join(ROOT, "configs", "exp027.json")))
E26 = json.load(open(os.path.join(ROOT, "configs", "exp026.json")))


def test_registration_changes_only_name_scoring():
    assert EXP["experiment"]["id"] == "EXP-027" and EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(EXP["experiment"]["changed_variables"]) == 1 and EXP["base_recipe"] == "configs/exp026.json"
    for k in ("model", "data", "train", "gates", "trained", "subject"):
        assert EXP[k] == E26[k], k
    assert EXP["eval"]["name_scoring"] == "mean" and E26["eval"].get("name_scoring", "sum") == "sum"
    assert EXP["eval"]["prefix_cache"] is True
    extra = ("name_scoring", "name_scoring_note", "prefix_cache", "prefix_cache_note")
    assert {k: v for k, v in EXP["eval"].items() if k not in extra} == E26["eval"]
    assert os.path.isfile(os.path.join(ROOT, EXP["experiment"]["registration"]))


def test_runner_reads_exp027_config():
    env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp027.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp022 as R; "
            "print(R.EID, R.guided_on(), R.EXP['eval']['call_decoding'], R.EXP['eval']['name_scoring'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp027", "True", "guided_copy", "mean"]


def test_kernel_points_at_exp027():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp027_kernel.py")).read()
    assert 'RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp027.json")' in src
    assert src.count("env=RUN_ENV") == 2 and src.count("env=TEST_ENV") == 1
    assert 'OUT = "/kaggle/working/exp027"' in src and "tests/test_exp027.py" in src
    assert "tests/test_guided_name_mean.py" in src and "tests/test_exp026.py" in src
    assert 'COMMIT = "@@COMMIT@@"' in src and '"--trained-ckpt"' in src and "EXP027 DONE" in src
