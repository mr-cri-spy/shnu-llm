"""EXP-013 measurement offline: cached texts, tiny tokenizer, gate arithmetic and the sha256 guard."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import run_exp013  # noqa: E402
from shnu_llm.tokenizer import train_tokenizer  # noqa: E402

EN = "the cat sat on the mat and the dog ran to the park"
HI = "बिल्ली चटाई पर बैठी और कुत्ता पार्क गया"


def setup(tmp_path, n_pairs=1600):
    tok = str(tmp_path / "tok.json")
    train_tokenizer(iter([EN] * 50), 300, tok)  # English-only, like the real one
    data = {"wikipedia": {l: [HI if l != "en" else EN] * 300 for l in run_exp013.LANGS},
            "pairs": [[EN, "billi chatai par baithi aur kutta park gaya"]] * n_pairs}
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "texts.json").write_text(json.dumps(data, ensure_ascii=False))
    return tok, str(cache)


def test_measure_and_gates(tmp_path):
    tok, cache = setup(tmp_path)
    out = str(tmp_path / "r.json")
    res = run_exp013.main(["--tokenizer", tok, "--out", out, "--cache", cache, "--allow-any-tokenizer"])
    w = res["shnu"]["wikipedia"]
    assert w["en"]["fertility_ratio"] == 1.0
    assert w["hi"]["fertility_ratio"] > 2.0  # Devanagari falls back to bytes in an English-only BPE
    assert res["shnu"]["hinglish"]["pairs"] == 1600
    assert res["gates"]["G0"] and res["gates"]["G1"]
    assert res["tokenizer_sha256_ok"] is False
    assert json.load(open(out))["gates"] == res["gates"]


def test_wrong_tokenizer_or_few_pairs_fail_g0(tmp_path):
    tok, cache = setup(tmp_path, n_pairs=100)
    res = run_exp013.main(["--tokenizer", tok, "--out", str(tmp_path / "r.json"), "--cache", cache])
    assert res["gates"]["G0"] is False and res["gates"]["PASS"] is False
