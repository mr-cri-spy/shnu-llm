import json, os
R = os.path.join(os.path.dirname(__file__), "..")
C = json.load(open(os.path.join(R, "configs/exp009.json")))
D = open(os.path.join(R, "docs/experiments/EXP-009.md")).read()


def test_pinned_single_variable():
    assert C["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert len(C["experiment"]["changed_variables"]) == 1
    g = C["gates"]
    assert (g["G1_bpb_max"], g["G2_rep_max"], g["G3_rep_max"]) == (1.045545, 0.10593, 0.09149)
    assert g["G4_fineweb_fraction"] == [0.10, 0.02]
    assert C["train"]["mix_weights"] == [0.9, 0.1]
    for s in ("1.045545", "0.10593", "0.09149", "G4", "0.9, 0.1"):
        assert s in D
