"""EXP-035: EXP-034 with LoRA rank 64 (registration and kernel)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = json.load(open(os.path.join(ROOT, "configs", "exp035.json")))
E34 = json.load(open(os.path.join(ROOT, "configs", "exp034.json")))


def test_registration_changes_only_the_rank():
    assert E["experiment"]["id"] == "EXP-035" and E["experiment"]["status"] == "REGISTERED, NOT RUN"
    a, b = dict(E["lora"]), dict(E34["lora"])
    assert (a.pop("r"), a.pop("alpha"), b.pop("r"), b.pop("alpha")) == (64, 128, 16, 32) and a == b
    for k in ("model", "eval", "gates", "train", "data"):
        assert E[k] == E34[k], k
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "rank 16 → 64", "Kiran's yes"):
        assert x in doc, x


def test_kernel():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp035_kernel.py")).read()
    assert 'SHNU_OPEN_CONFIG="configs/exp035.json"' in src and 'SHNU_EXP_CONFIG="configs/exp034_data.json"' in src
    assert 'OUT = "/kaggle/working/exp035"' in src and "EXP035 DONE" in src and "tests/test_exp035.py" in src
