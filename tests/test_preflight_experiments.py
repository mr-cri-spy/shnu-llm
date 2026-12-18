import importlib.util, json, os, shutil
R = os.path.join(os.path.dirname(__file__), "..")
spec = importlib.util.spec_from_file_location("pf", os.path.join(R, "scripts/preflight_experiments.py"))
pf = importlib.util.module_from_spec(spec); spec.loader.exec_module(pf)


def test_repo_registrations_ready():
    assert pf.main() == 0


def _mk(tmp_path, doc_text):
    (tmp_path / "configs").mkdir(exist_ok=True); (tmp_path / "docs/experiments").mkdir(parents=True, exist_ok=True)
    (tmp_path / "configs/v0.2.json").write_text("{}")
    cfg = {"experiment": {"id": "EXP-X", "status": "REGISTERED, NOT RUN", "registration": "docs/experiments/EXP-X.md",
                          "changed_variables": ["a"]}, "base_recipe": "configs/v0.2.json", "gates": {"G1": 1.5}}
    (tmp_path / "configs/expx.json").write_text(json.dumps(cfg))
    (tmp_path / "docs/experiments/EXP-X.md").write_text(doc_text)
    return str(tmp_path / "configs/expx.json")


def test_detects_gate_missing_from_doc(tmp_path):
    assert pf.check(_mk(tmp_path, "no numbers"), str(tmp_path))
    assert not pf.check(_mk(tmp_path, "limit 1.5"), str(tmp_path))


def test_new_base_model_needs_listed_variables_and_statement(tmp_path):
    (tmp_path / "configs").mkdir(); (tmp_path / "docs/experiments").mkdir(parents=True)
    (tmp_path / "configs/base.json").write_text("{}")
    cfg = {"experiment": {"id": "EXP-X", "status": "REGISTERED", "registration": "docs/experiments/X.md",
                          "kind": "new_base_model", "changed_variables": ["a", "b"]},
           "base_recipe": "configs/base.json", "gates": {"G1": 0.5}}
    (tmp_path / "configs/expx.json").write_text(json.dumps(cfg))
    (tmp_path / "docs/experiments/X.md").write_text("gate 0.5; this is not a single-variable ablation")
    assert pf.check(str(tmp_path / "configs/expx.json"), str(tmp_path)) == []
    (tmp_path / "docs/experiments/X.md").write_text("gate 0.5")
    assert any("not a single-variable" in p for p in pf.check(str(tmp_path / "configs/expx.json"), str(tmp_path)))
    cfg["experiment"]["changed_variables"] = ["a"]
    (tmp_path / "configs/expx.json").write_text(json.dumps(cfg))
    assert any("list its changed" in p for p in pf.check(str(tmp_path / "configs/expx.json"), str(tmp_path)))
