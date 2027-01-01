"""EXP-033: EXP-032 with 48,000 training conversations (registration and kernel)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = json.load(open(os.path.join(ROOT, "configs", "exp033.json")))
E32 = json.load(open(os.path.join(ROOT, "configs", "exp032.json")))


def test_registration_changes_only_the_sample():
    assert E["experiment"]["id"] == "EXP-033" and E["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert E["experiment"]["changed_variables"] == ["train.conversations 24000 -> 48000 (vs EXP-032)"]
    a, b = dict(E["train"]), dict(E32["train"])
    assert a.pop("conversations") == 48000 and b.pop("conversations") == 24000 and a == b
    for k in ("model", "eval", "gates", "lora"):
        assert E[k] == E32[k], k
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "48,000", "24,000", "Kiran's yes"):
        assert x in doc, x


def test_runner_reads_the_open_config():
    env = dict(os.environ, SHNU_OPEN_CONFIG="configs/exp033.json")
    code = ("import sys; sys.path.insert(0, 'scripts'); sys.path.insert(0, 'src'); import run_exp032 as R; "
            "print(R.EID, R.EXP['train']['conversations'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["exp033", "48000"]


def test_kernel():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp033_kernel.py")).read()
    assert 'SHNU_OPEN_CONFIG="configs/exp033.json"' in src and 'OUT = "/kaggle/working/exp033"' in src
    assert "scripts/run_exp032.py" in src and "EXP033 DONE" in src and "tests/test_exp033.py" in src
