"""Predict-then-retrieve evaluation (EXP-012).

Query i = Pred(Enc(Text_i)) from ``jepa.last_token_embedding``; key j = Enc(Code_j). The model
"answers" conversation i by picking the key with the highest cosine similarity. Query i's correct
key is key i, so the metrics read the rank of the diagonal. A lexical TF-IDF baseline scores the
same pairs from raw text, so a neural score can be compared with a no-model one.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

_WORD = re.compile(r"\w+", re.UNICODE)


def similarity(queries: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """(Q, K) cosine similarity matrix."""
    return F.normalize(queries.float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T


def diagonal_ranks(sim: torch.Tensor) -> torch.Tensor:
    """1-based rank of key i among all keys for query i (ties count against the query)."""
    if sim.dim() != 2 or sim.size(0) > sim.size(1):
        raise ValueError("sim must be (Q, K) with Q <= K; key i is the answer to query i")
    q = torch.arange(sim.size(0))
    correct = sim[q, q].unsqueeze(1)
    others = sim.clone()
    others[q, q] = float("-inf")
    return 1 + (others >= correct).sum(dim=1)


def retrieval_metrics(sim: torch.Tensor) -> Dict[str, float]:
    ranks = diagonal_ranks(sim).float()
    return {
        "n_queries": int(sim.size(0)),
        "n_keys": int(sim.size(1)),
        "top1": (ranks == 1).float().mean().item(),
        "top5": (ranks <= 5).float().mean().item(),
        "mrr": (1.0 / ranks).mean().item(),
        "chance_top1": 1.0 / sim.size(1),
    }


def tfidf_similarity(query_texts: Sequence[str], key_texts: Sequence[str]) -> torch.Tensor:
    """(Q, K) cosine similarity of lowercase word TF-IDF vectors; IDF is fitted on the keys."""
    def words(t: str) -> List[str]:
        return _WORD.findall(t.lower())

    key_words = [words(t) for t in key_texts]
    df = Counter(w for ws in key_words for w in set(ws))
    n = len(key_texts)
    vocab = {w: i for i, w in enumerate(sorted(df))}
    idf = torch.tensor([math.log((1 + n) / (1 + df[w])) + 1.0 for w in sorted(df)])

    def vec(ws: List[str]) -> torch.Tensor:
        v = torch.zeros(len(vocab))
        for w, c in Counter(ws).items():
            if w in vocab:
                v[vocab[w]] = c
        return v * idf

    Qm = torch.stack([vec(words(t)) for t in query_texts]) if vocab else torch.zeros(len(query_texts), 1)
    Km = torch.stack([vec(ws) for ws in key_words]) if vocab else torch.zeros(n, 1)
    return F.normalize(Qm, dim=-1) @ F.normalize(Km, dim=-1).T


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Probability a random positive outscores a random negative (ties count 0.5). NaN if one class is empty."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def escalation_auroc(sim: torch.Tensor) -> float:
    """How well the best similarity predicts a correct top-1 pick (the 'escalate when unsure' signal)."""
    best = sim.max(dim=1).values.tolist()
    correct = (diagonal_ranks(sim) == 1).int().tolist()
    return auroc(best, correct)
