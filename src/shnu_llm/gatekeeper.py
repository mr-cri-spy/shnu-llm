"""Gatekeeper helpers for EXP-021: SHNU GPT as a cheap front line that answers tool requests it is
sure of and hands the rest to a larger model.

Three pieces, all pure Python except ``score_reply``:

- BFCL conversion: Berkeley Function Calling Leaderboard rows (``question`` / ``function`` /
  ``ground_truth``) become SHNU messages in the EXP-016 tool format (``shnu_llm.toolcall``).
- ``ast_match``: a simplified BFCL AST check of one call against BFCL's ``possible_answer``. It follows
  BFCL's rules (right name, no unknown parameters, every required parameter present, each value in the
  allowed list, strings compared after BFCL-style standardisation) but is NOT the official checker, so
  its numbers are close to, not identical with, leaderboard numbers.
- Selective prediction: confidence per reply, a threshold chosen on a calibration split, and coverage /
  precision on a test split.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from . import toolcall as TC

_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
_STD_RE = re.compile(r"[ ,./\-_*^]")


# ---------------------------------------------------------------- BFCL conversion
def _convert_schema(s):
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k == "type" and isinstance(v, str):
                out[k] = _TYPE_MAP.get(v, v)
            else:
                out[k] = _convert_schema(v)
        return out
    if isinstance(s, list):
        return [_convert_schema(x) for x in s]
    return s


def bfcl_tools(functions: Sequence[Dict]) -> List[Dict]:
    """BFCL function docs -> JSON-schema style tools as glaive (and so SHNU GPT) saw them."""
    return [{"name": f["name"], "description": f.get("description", ""),
             "parameters": _convert_schema(f.get("parameters", {}))} for f in functions]


def bfcl_case(row: Dict, answer: Optional[Dict], category: str) -> Optional[Dict]:
    """One single-turn BFCL row -> {"id", "category", "messages", "answer"}; None if not single-turn."""
    q = row.get("question") or []
    if len(q) != 1 or len(q[0]) != 1 or q[0][0].get("role") != "user":
        return None
    msgs = [{"role": "system", "content": TC.system_prompt(bfcl_tools(row["function"]))},
            {"role": "user", "content": q[0][0]["content"]}]
    gt = answer["ground_truth"] if answer else None
    return {"id": row["id"], "category": category, "messages": msgs, "answer": gt}


# ---------------------------------------------------------------- simplified BFCL AST check
def _std(s: str) -> str:
    return _STD_RE.sub("", s).lower().replace("'", '"')


def _value_ok(v, allowed) -> bool:
    if isinstance(allowed, bool) or isinstance(v, bool):
        return isinstance(v, bool) and isinstance(allowed, bool) and v == allowed
    if isinstance(allowed, (int, float)):
        return isinstance(v, (int, float)) and math.isclose(float(v), float(allowed), rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(allowed, str):
        return isinstance(v, str) and _std(v) == _std(allowed)
    if isinstance(allowed, list):
        return isinstance(v, list) and len(v) == len(allowed) and all(_value_ok(a, b) for a, b in zip(v, allowed))
    if isinstance(allowed, dict):
        return isinstance(v, dict) and _params_ok(v, allowed)
    return v == allowed


def _params_ok(args: Dict, spec: Dict) -> bool:
    """``spec`` maps each parameter to a list of allowed values ("" in the list = may be omitted)."""
    if not isinstance(args, dict) or set(args) - set(spec):
        return False
    for p, allowed in spec.items():
        opts = allowed if isinstance(allowed, list) else [allowed]
        if p not in args:
            if "" not in opts:
                return False
            continue
        if not any(_value_ok(args[p], a) for a in opts if a != ""):
            return False
    return True


def ast_match(call: Optional[Dict], ground_truth: Sequence[Dict]) -> bool:
    """True if ``call`` ({"name", "arguments"}) matches the single expected call in ``ground_truth``."""
    if call is None or not ground_truth or len(ground_truth) != 1:
        return False
    (name, spec), = ground_truth[0].items()
    return call.get("name") == name and _params_ok(call.get("arguments", {}), spec)


# ---------------------------------------------------------------- selective prediction
def is_calibration(case_id: str) -> bool:
    """Fixed half split by hash of the case id (blake2b, as the data splits use)."""
    h = hashlib.blake2b(case_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "little") % 2 == 0


def span_scores(token_probs: Sequence[float]) -> Dict[str, float]:
    """Two confidences over a reply's decision span: the lowest token probability, and the mean
    log-probability. Empty span -> zero confidence."""
    if not token_probs:
        return {"min_prob": 0.0, "mean_logprob": -1e9}
    return {"min_prob": float(min(token_probs)),
            "mean_logprob": float(sum(math.log(max(p, 1e-12)) for p in token_probs) / len(token_probs))}


def coverage_precision(scores: Sequence[float], correct: Sequence[bool], tau: float) -> Dict:
    kept = [c for s, c in zip(scores, correct) if s >= tau]
    n = len(scores)
    return {"n": n, "kept": len(kept), "coverage": round(len(kept) / n, 6) if n else 0.0,
            "precision": round(sum(kept) / len(kept), 6) if kept else None}


def choose_threshold(scores: Sequence[float], correct: Sequence[bool], target_precision: float,
                     min_kept: int) -> Optional[float]:
    """Lowest threshold (largest coverage) whose kept set has precision >= target and at least
    ``min_kept`` items. None if no threshold reaches the target."""
    order = sorted(zip(scores, correct), key=lambda t: -t[0])
    best, good = None, 0
    for i, (s, c) in enumerate(order, 1):
        good += c
        nxt = order[i][0] if i < len(order) else None
        if nxt is not None and nxt == s:
            continue                                   # a threshold keeps all items tied at s
        if i >= min_kept and good / i >= target_precision:
            best = s
    return best


def pick_score(cal: Sequence[Dict], target_precision: float, min_kept: int) -> Tuple[Optional[str], Optional[float], Dict]:
    """Choose the score kind and threshold on the calibration split only: the kind with the larger
    calibration coverage at the target precision (ties -> min_prob)."""
    out = {}
    for kind in ("min_prob", "mean_logprob"):
        s = [c["scores"][kind] for c in cal]
        ok = [c["correct"] for c in cal]
        tau = choose_threshold(s, ok, target_precision, min_kept)
        out[kind] = {"tau": tau, **(coverage_precision(s, ok, tau) if tau is not None else {"coverage": 0.0})}
    kinds = [k for k in ("min_prob", "mean_logprob") if out[k]["tau"] is not None]
    if not kinds:
        return None, None, out
    best = max(kinds, key=lambda k: (out[k]["coverage"], k == "min_prob"))
    return best, out[best]["tau"], out


def decision_span(reply_ids: Sequence[int], is_call: bool, probe: int) -> int:
    """How many reply tokens carry the decision: the whole call, or the first ``probe`` tokens of a
    plain reply (the choice not to call)."""
    return len(reply_ids) if is_call else min(probe, len(reply_ids))


def score_reply(model, prompt_ids: Sequence[int], reply_ids: Sequence[int], span: int, device: str) -> List[float]:
    """Model probabilities of the first ``span`` reply tokens, teacher-forced in one forward pass.
    Greedy calls are decoded plainly, so these equal the probabilities seen while generating them."""
    import torch
    if span <= 0:
        return []
    ids = list(prompt_ids) + list(reply_ids[:span])
    block = model.cfg.block_size
    ids = ids[-(block + 1):]
    x = torch.tensor([ids[:-1]], device=device)
    with torch.no_grad():
        lg = model(x)[0][0].float()
    probs = torch.softmax(lg[-span:], -1)
    tgt = torch.tensor(ids[-span:], device=device)
    return probs.gather(1, tgt[:, None])[:, 0].tolist()
