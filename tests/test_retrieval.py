import json
import math
import os

import torch

from shnu_llm.retrieval import (auroc, diagonal_ranks, escalation_auroc, retrieval_metrics,
                                similarity, tfidf_similarity)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_perfect_and_reversed_retrieval():
    keys = torch.eye(4)
    m = retrieval_metrics(similarity(keys, keys))
    assert m["top1"] == 1.0 and m["mrr"] == 1.0 and m["chance_top1"] == 0.25
    rev = retrieval_metrics(similarity(keys.flip(0), keys))
    assert rev["top1"] == 0.0


def test_ties_count_against_query_and_shape_check():
    sim = torch.zeros(3, 3)
    assert diagonal_ranks(sim).tolist() == [3, 3, 3]
    try:
        diagonal_ranks(torch.zeros(4, 3))
    except ValueError:
        pass
    else:
        raise AssertionError("Q > K must be rejected")


def test_extra_distractor_keys_allowed():
    q = torch.eye(2, 5)
    k = torch.eye(5)
    m = retrieval_metrics(similarity(q, k))
    assert m["n_keys"] == 5 and m["top1"] == 1.0 and m["chance_top1"] == 0.2


def test_tfidf_matches_shared_words():
    sim = tfidf_similarity(["refund my order", "book a table"], ["Your refund is processed for the order", "Table booked, see you"])
    assert sim[0, 0] > sim[0, 1]
    assert retrieval_metrics(sim)["n_queries"] == 2


def test_auroc_and_escalation():
    assert auroc([0.9, 0.8, 0.1], [1, 1, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert math.isnan(auroc([0.1], [1]))
    sim = torch.tensor([[0.9, 0.1], [0.4, 0.3]])  # q0 confident+right, q1 less confident+wrong
    assert escalation_auroc(sim) == 1.0


def test_exp012_config_consistent():
    cfg = json.load(open(os.path.join(ROOT, "configs", "exp012.json")))
    assert len(cfg["experiment"]["changed_variables"]) == 1
    assert cfg["gates"]["G1_min_seed_wins"] == len(cfg["seeds"]) == 3
    assert set(cfg["arms"]) == {"A_control", "B_jepa"}
    ex11 = json.load(open(os.path.join(ROOT, "configs", "exp011.json")))
    assert cfg["seeds"] == ex11["train"]["seeds"]
