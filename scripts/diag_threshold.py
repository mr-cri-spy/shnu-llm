"""EXP-036 diagnostics (reported, never gated): the call / no-call decision of the open tool-call model.

1. ``disagreements``: samples of held-out glaive call cases answered without a call, and no-call cases answered
   with one, so the labels can be read next to the replies.
2. ``sweep``: the first reply token decides call or not. margin = logit(<tool_call>) - max other logit at that
   position; greedy calls iff margin > 0. With a bias b >= 0 a case calls iff margin + b > 0; a case that flips to a
   call is decoded again with "<tool_call>" forced as its first token. b is chosen on the odd half of the held-out
   cases (by blake2b of the id) as the largest call exact that keeps glaive no-call >= 0.89 and hand-off >= 0.86 on
   that half; the even half and BFCL are then reported at that b. Picking b on the same cases that are reported
   would flatter it, hence the split.
"""
from __future__ import annotations

import hashlib
import json

import torch

GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]


def half(cid: str) -> int:
    return int(hashlib.blake2b(cid.encode(), digest_size=2).hexdigest(), 16) % 2


@torch.no_grad()
def margins(model, tok, prompts, call_id: int, batch: int, device: str):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [0.0] * len(prompts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        logits = model(**enc).logits[:, -1, :].float()           # left padding: last position is the next token
        c = logits[:, call_id].clone()
        logits[:, call_id] = float("-inf")
        m = (c - logits.max(dim=-1).values).tolist()
        for i, v in zip(idx, m):
            out[i] = v
    return out


def disagreements(rows, cases_by_id, k: int = 30):
    def last_user(c):
        return next((m["content"] for m in reversed(c["messages"]) if m["role"] == "user"), "")[:300]
    out = {}
    for cat, err in (("glaive_call", "no_call"), ("glaive_no_call", "called"), ("toolace_call", "wrong_values")):
        sel = [r for r in rows if r["category"] == cat and r.get("error") == err][:k]
        out[f"{cat}:{err}"] = [{"id": r["id"], "user": last_user(cases_by_id[r["id"]]),
                                "reference": cases_by_id[r["id"]]["reference"][:300], "reply": r["reply"][:200]}
                               for r in sel]
    return out


def score(rows_at_b, gates):
    by = {}
    for r in rows_at_b:
        b = by.setdefault(r["category"], [0, 0])
        b[0] += 1
        b[1] += r["correct"]
    acc = {k: (v[1] / v[0] if v[0] else None) for k, v in by.items()}
    ce = [by.get(k, [0, 0]) for k in ("glaive_call", "toolace_call")]
    n = sum(x[0] for x in ce)
    exact = sum(x[1] for x in ce) / n if n else None
    return {"exact": exact, "no_call": acc.get("glaive_no_call"), "handoff": acc.get("handoff"),
            "irrelevance": acc.get("irrelevance"), "n": {k: v[0] for k, v in by.items()}}


def run(model, tok, prompts_rows, cases_by_id, judge, from_reply, generate, batch, device, n_new, gates):
    """prompts_rows: [(prompt, row)] for held-out and BFCL cases (row as run_exp031.run_cases writes it)."""
    call_id = tok.convert_tokens_to_ids("<tool_call>")
    prompts = [p for p, _ in prompts_rows]
    m = margins(model, tok, prompts, call_id, batch, device)
    need = [i for i, (_, r) in enumerate(prompts_rows) if not r["is_call"] and m[i] > -GRID[-1]]
    forced = generate(model, tok, [prompts[i] + "<tool_call>" for i in need], n_new, batch, device)
    ftext = {i: from_reply("<tool_call>" + raw) for i, (raw, _, _) in zip(need, forced)}

    def rows_at(b, keep):
        out = []
        for i, (p, r) in enumerate(prompts_rows):
            if not keep(r):
                continue
            if not r["is_call"] and m[i] + b > 0 and i in ftext:
                out.append({**r, "correct": judge(cases_by_id[r["id"]], ftext[i]), "is_call": True})
            else:
                out.append(r)
        return out

    held = lambda r: r["id"] in cases_by_id and r["category"] in ("glaive_call", "toolace_call", "glaive_no_call", "handoff")  # noqa: E731
    fit = {b: score(rows_at(b, lambda r: held(r) and half(r["id"]) == 1), gates) for b in GRID}
    ok = [b for b in GRID if (fit[b]["no_call"] is None or fit[b]["no_call"] >= 0.89)
          and (fit[b]["handoff"] is None or fit[b]["handoff"] >= 0.86)]
    best = max(ok, key=lambda b: (fit[b]["exact"] or 0, -b)) if ok else 0.0
    ev = score(rows_at(best, lambda r: held(r) and half(r["id"]) == 0), gates)
    bf = rows_at(best, lambda r: r["category"] in ("simple_python", "multiple", "irrelevance"))
    calls = [r for r in bf if r["is_call"]]
    bfs = {"irrelevance": score(bf, gates)["irrelevance"],
           "precision": (sum(r["correct"] for r in calls) / len(calls)) if calls else None}
    rep = {"grid": GRID, "fit_half": fit, "chosen_b": best, "eval_half_at_b": ev, "bfcl_at_b": bfs,
           "margin_quantiles": {cat: _q([m[i] for i, (_, r) in enumerate(prompts_rows) if r["category"] == cat])
                                for cat in ("glaive_call", "glaive_no_call", "handoff", "irrelevance")},
           "forced": len(need)}
    print("SWEEP", json.dumps(rep), flush=True)
    return rep


def _q(xs):
    if not xs:
        return None
    xs = sorted(xs)
    return [round(xs[int(f * (len(xs) - 1))], 3) for f in (0.1, 0.25, 0.5, 0.75, 0.9)]
