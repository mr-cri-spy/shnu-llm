"""scripts/hf_jobs/pilot32_job.py: job spec, cost cap, bootstrap safety, report parsing (offline)."""
import importlib.util
import json
import os

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
spec_ = importlib.util.spec_from_file_location("pilot32_job", os.path.join(ROOT, "scripts/hf_jobs/pilot32_job.py"))
J = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(J)
SHA = "0123456789abcdef0123456789abcdef01234567"


def test_spec_is_t4_with_hard_timeout_and_pinned_commit():
    s = J.spec(SHA)
    assert s["flavor"] == "t4-small" and s["timeout"] == "60m" and s["name"] == "shnu-pilot32"
    assert s["image"].startswith("pytorch/pytorch:") and "cuda" in s["image"]
    code = s["command"][2]
    assert s["command"][:2] == ["python", "-c"]
    assert f'SHA = "{SHA}"' in code and "@@COMMIT@@" not in code
    compile(code, "bootstrap", "exec")


def test_cost_cap():
    assert J.max_cost_usd("60m") == 0.40
    assert J.max_cost_usd("45m") == 0.30
    with pytest.raises(ValueError):
        J.max_cost_usd("2h")


@pytest.mark.parametrize("bad", ["abc", "0123456789abcdef", "G" * 40, "main"])
def test_refuses_unpinned_commits(bad):
    with pytest.raises(ValueError):
        J.bootstrap(bad)


def test_bootstrap_rejects_unsafe_tar_members_and_defaults_to_cuda():
    code = J.bootstrap(SHA)
    assert "unsafe tar member" in code and 'm.issym() or m.islnk()' in code
    assert '["--device", "cuda"]' in code
    assert "codeload.github.com/mr-cri-spy/shnu-llm/tar.gz/" in code


def test_parse_report_and_missing_markers():
    rep = {"smoke": False, "results": [], "recommendation": {"rule": "R3"}}
    logs = "noise\nPILOT32_JSON_BEGIN\n" + json.dumps(rep) + "\nPILOT32_JSON_END\nmore"
    assert J.parse_report(logs) == rep
    with pytest.raises(ValueError):
        J.parse_report("job killed by timeout")


def test_print_spec_cli(capsys):
    assert J.main(["--commit", SHA, "--print-spec"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["max_cost_usd"] == 0.40 and out["flavor"] == "t4-small"
