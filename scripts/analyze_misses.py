"""Why held-out tool-call cases miss (G5): sorts the misses of a finished run by type, with counts and examples.

CPU only. Joins a run's <eid>_cases.jsonl with the EXP-030 held-out cases rebuilt from the val split, then looks at
the request, the reference answer and the model's reply. Nothing here is gated; it explains the G5 number.

Usage: python scripts/analyze_misses.py --val <sft_dir>/val.jsonl --cases <run>/exp035_cases.jsonl [--out report.json]
(SHNU_EXP_CONFIG=configs/exp030.json, as the gate eval used.)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from shnu_llm import toolcall as TC  # noqa: E402

CALL_CATS = ("glaive_call", "toolace_call")
ASK = re.compile(r"\?\s*$|\?\s|could you (please )?(provide|tell|give|share)|please (provide|tell|give|share)|"
                 r"can you (please )?(provide|tell|give|share)|i need (the|some|more|your)|what is the|which ",
                 re.I)
CANT = re.compile(r"\b(can't|cannot|can not|unable|not able|don't have|do not have|i'm sorry|i am sorry|"
                  r"apologi[sz]e|beyond my|outside my|not possible)\b", re.I)


def norm(v):
    """A value with formatting noise removed: case, spaces, punctuation, int/float/str-of-number."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        s = v.strip()
        try:
            return round(float(s.replace(",", "")), 6)
        except ValueError:
            pass
        return re.sub(r"[^0-9a-z]+", "", s.lower())
    if isinstance(v, list):
        return sorted((json.dumps(norm(x), sort_keys=True) for x in v))
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v


def reply_kind(text: str) -> str:
    """How a reply that is not a call reads."""
    if ASK.search(text):
        return "asks the user for details"
    if CANT.search(text):
        return "says it can't"
    return "answers in words"


def user_text(messages) -> str:
    return " ".join(m["content"] for m in messages if m["role"] == "user")


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)


def invented(args: dict, text: str) -> list:
    """String argument values (3+ chars) that appear nowhere in the user's words, after normalising."""
    t = norm(text)
    out = []
    for k, v in args.items():
        for s in strings(v):
            n = norm(s)
            if isinstance(n, str) and len(n) >= 3 and n not in t:
                out.append(k)
                break
    return out


def defaults(tools, name):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == name:
            p = f.get("parameters") or {}
            return set(p.get("required") or []), set((p.get("properties") or {}))
    return set(), set()


def short(s, n=170):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def classify(case, row):
    """(type, detail) for one missed call case."""
    err, reply = row["error"], row.get("reply") or ""
    ref = TC.parse_call(case["reference"]) or {}
    if err == "no_call":
        return "answered in words: " + reply_kind(reply), ""
    if err == "wrong_values":
        got = (TC.parse_call(reply) or {}).get("arguments") or {}
        want = ref.get("arguments") or {}
        diff = [k for k in want if got.get(k) != want.get(k)]
        fmt = all(norm(got.get(k)) == norm(want.get(k)) for k in diff)
        return ("wrong values: format only" if fmt else "wrong values: different value"), \
            "; ".join(f"{k}: got {json.dumps(got.get(k))[:60]} want {json.dumps(want.get(k))[:60]}" for k in diff[:3])
    if err in ("extra_args", "missing_args"):
        got = (TC.parse_call(reply) or {}).get("arguments") or {}
        want = ref.get("arguments") or {}
        tools = TC.tools_from_system(case["messages"][0]["content"])
        req, _ = defaults(tools, ref.get("name"))
        if err == "extra_args":
            extra = sorted(set(got) - set(want))
            kind = "extra optional args" if not (set(extra) & req) else "extra args"
            return kind, "extra " + ", ".join(extra)
        miss = sorted(set(want) - set(got))
        kind = "left out optional args" if not (set(miss) & req) else "left out required args"
        return kind, "missing " + ", ".join(miss)
    return {"handoff": "said no tool fits (hand-off)", "wrong_name": "wrong tool",
            "unclosed": "call cut off at the token cap", "unparsed": "malformed call"}.get(err, err), ""


def analyse(cases, rows, n_examples=3):
    by_key = {(c["id"], c["category"]): c for c in cases}
    rep = {"joined": 0, "unjoined": 0, "call_misses": {}, "no_call_misses": {}, "reference_checks": {}}
    groups = defaultdict(list)
    ref_inv = Counter()
    ref_n = Counter()
    nc = defaultdict(list)
    for r in rows:
        c = by_key.get((r["id"], r["category"]))
        if c is None:
            rep["unjoined"] += r["category"] in CALL_CATS + ("glaive_no_call",)
            continue
        rep["joined"] += 1
        if r["category"] in CALL_CATS:
            ref = TC.parse_call(c["reference"]) or {}
            inv = invented(ref.get("arguments") or {}, user_text(c["messages"]))
            outcome = "hit" if r["correct"] else r["error"]
            ref_n[outcome] += 1
            ref_inv[outcome] += bool(inv)
            if r["correct"]:
                continue
            kind, detail = classify(c, r)
            groups[kind].append({"category": r["category"], "request": short(user_text(c["messages"])[-300:]),
                                 "reference": short(c["reference"]), "reply": short(r.get("reply") or ""),
                                 "detail": detail, "reference_invents": inv, "prompt_tokens": r.get("prompt_tokens")})
        elif r["category"] == "glaive_no_call" and not r["correct"]:
            kind = "reference " + reply_kind(c["reference"])
            p = TC.parse_call(r.get("reply") or "") or {}
            nc[kind].append({"request": short(user_text(c["messages"])[-300:]), "reference": short(c["reference"]),
                             "reply": short(r.get("reply") or ""),
                             "call_invents": invented(p.get("arguments") or {}, user_text(c["messages"]))})
    total = sum(len(v) for v in groups.values())
    for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        rep["call_misses"][k] = {"n": len(v), "share": round(len(v) / max(1, total), 3),
                                 "reference_invents_values": sum(bool(x["reference_invents"]) for x in v),
                                 "examples": v[:n_examples]}
    for k, v in sorted(nc.items(), key=lambda kv: -len(kv[1])):
        rep["no_call_misses"][k] = {"n": len(v), "call_invents_values": sum(bool(x["call_invents"]) for x in v),
                                    "examples": v[:n_examples]}
    rep["reference_checks"] = {k: {"n": ref_n[k], "reference_has_value_not_in_request": ref_inv[k]} for k in ref_n}
    rep["call_miss_total"] = total
    return rep


def print_report(rep):
    print(f"MISSES joined {rep['joined']} unjoined {rep['unjoined']} call misses {rep['call_miss_total']}", flush=True)
    for k, g in rep["call_misses"].items():
        print(f"MISS_TYPE {g['n']:4d} ({g['share']:.0%}) {k} | reference has a value the user never gave: "
              f"{g['reference_invents_values']}", flush=True)
        for e in g["examples"]:
            print(f"  EX [{e['category']}] USER: {e['request']}\n     REF: {e['reference']}\n     GOT: {e['reply']}"
                  + (f"\n     DIFF: {e['detail']}" if e["detail"] else ""), flush=True)
    for k, g in rep["no_call_misses"].items():
        print(f"NOCALL_TYPE {g['n']:4d} {k} | model call has a value the user never gave: {g['call_invents_values']}",
              flush=True)
        for e in g["examples"]:
            print(f"  EX USER: {e['request']}\n     REF: {e['reference']}\n     GOT: {e['reply']}", flush=True)
    print("REFCHECK", json.dumps(rep["reference_checks"]), flush=True)


def main(argv=None) -> int:
    import run_exp022 as R22
    from run_exp016 import load_jsonl
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cases = R22.held_out_cases(load_jsonl(a.val))
    rows = [json.loads(line) for line in open(a.cases) if line.strip()]
    rep = analyse(cases, rows)
    print_report(rep)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
