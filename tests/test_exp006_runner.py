"""EXP-006 runner static checks (no GPU, no data): importable, gates read from the registered config,
baseline-reproduction constants match the registration, kernel is syntactically valid and unpinned."""
import importlib.util
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
SCRIPTS = os.path.join(ROOT, "scripts")


def _load():
    sys.path.insert(0, SCRIPTS)
    spec = importlib.util.spec_from_file_location("run_exp006", os.path.join(SCRIPTS, "run_exp006.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_runner_imports_and_reads_registered_config():
    m = _load()
    reg = json.load(open(os.path.join(ROOT, "configs/exp006.json")))
    assert m.EXP == reg
    assert callable(m.train) and callable(m.evaluate) and callable(m.harness)


def test_runner_baseline_constants_match_registration():
    src = open(os.path.join(SCRIPTS, "run_exp006.py")).read()
    doc = open(os.path.join(ROOT, "docs/experiments/EXP-006.md")).read()
    for s in ("1.040343", "0.0963", "0.6907"):
        assert s in src and s in doc
    # gates must come from the config, never hard-coded in the runner
    for s in ("1.040343, 0.10593", "0.10593", "0.6562"):
        assert s not in src.split("g1 =")[1]


def test_kernel_compiles_and_commit_placeholder_not_baked():
    p = os.path.join(SCRIPTS, "kaggle/exp006_kernel.py")
    src = open(p).read()
    compile(src, p, "exec")
    assert 'COMMIT = "@@COMMIT@@"' in src
