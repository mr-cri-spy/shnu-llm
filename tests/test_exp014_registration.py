import json, os
R = os.path.join(os.path.dirname(__file__), "..")
C = json.load(open(os.path.join(R, "configs/exp014.json")))
D = open(os.path.join(R, "docs/experiments/EXP-014.md")).read()


def test_pinned_single_variable():
    assert C["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(C["experiment"]["changed_variables"]) == 1
    a, b = C["arms"]["A_control"], C["arms"]["B_treatment"]
    assert a == {"optimizer": "adamw", "lr_schedule": "cosine"}
    assert {k for k in a if a[k] != b[k]} == {"optimizer"}
    g = C["gates"]
    assert (g["G1_steps_to_match_max"], g["G2_step_time_ratio_max"]) == (1500, 1.15)
    assert C["overrides"]["max_steps"] == 2000
    for s in ("1500", "1.15", "G1", "G2", "G3", "NOT RUN"):
        assert s in D
