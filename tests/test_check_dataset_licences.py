"""scripts/check_dataset_licences.py: comparison logic (offline) and the recorded check."""
import importlib.util
import json
import os
from types import SimpleNamespace

HERE = os.path.dirname(__file__)
spec = importlib.util.spec_from_file_location(
    "check_dataset_licences", os.path.join(HERE, "..", "scripts", "check_dataset_licences.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def info(lic, sha="abc"):
    return SimpleNamespace(sha=sha, last_modified="2024-01-04", card_data=None if lic is None else {"license": lic})


def test_normalize_handles_str_list_none():
    assert M.normalize(None) == []
    assert M.normalize("ODC-By") == ["odc-by"]
    assert M.normalize(["gfdl", "CC-BY-SA-3.0"]) == ["cc-by-sa-3.0", "gfdl"]


def test_match_and_mismatch_and_missing_card():
    ds = [{"repo": "a/x", "use": "u", "expected": ["apache-2.0"]},
          {"repo": "b/y", "use": "u", "expected": ["cc-by-sa-3.0"]},
          {"repo": "c/z", "use": "u", "expected": ["odc-by"]}]
    table = {"a/x": info("apache-2.0"), "b/y": info("cc-by-nc-4.0"), "c/z": info(None)}
    rows = M.check(lambda r: table[r], ds)
    assert [r["match"] for r in rows] == [True, False, False]
    assert rows[2]["card_licence"] == []


def test_recorded_check_covers_every_dataset_and_all_match():
    d = json.load(open(os.path.join(HERE, "..", "docs", "data_licences.json")))
    assert {r["repo"] for r in d["datasets"]} == {x["repo"] for x in M.DATASETS}
    assert all(r["match"] for r in d["datasets"])
    assert all(len(r["revision"]) == 40 for r in d["datasets"])
