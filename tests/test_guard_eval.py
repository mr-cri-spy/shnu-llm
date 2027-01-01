"""Promise guard: fires on promises only, and the numbers move as the re-decoded replies say."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import guard_eval as G  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402

CALL = TC.format_call("tip", {"bill": 50})


def row(i, cat, reply, correct):
    return {"id": i, "category": cat, "reply": reply, "is_call": TC.is_call(reply), "handoff": TC.is_handoff(reply),
            "correct": correct}


def test_guard():
    rows = [row("a", "glaive_call", "Sure, let me calculate the tip for you.", False),
            row("b", "glaive_call", CALL, True),
            row("c", "glaive_call", "Which bill do you mean?", False),
            row("d", "irrelevance", "Sure, I can help with that.", True),
            row("e", "glaive_no_call", "Sure, let me check that.", True),
            row("f", "handoff", TC.HANDOFF, True)]
    assert [G.fires(r) for r in rows] == [True, False, False, True, True, False]
    cases = {(r["id"], r["category"]): {"id": r["id"], "category": r["category"]} for r in rows}
    judge = lambda c, t: c["category"] == "glaive_call" and t == CALL  # noqa: E731
    new, idx = G.apply_guard(rows, cases, lambda ps: [CALL] * len(ps), judge, lambda c: c["id"])
    assert idx == [0, 3, 4]
    b, a = G.numbers(rows, frozenset({"e"})), G.numbers(new, frozenset({"e"}))
    assert (b["held_out_exact"], a["held_out_exact"]) == (round(1 / 3, 4), round(2 / 3, 4))
    assert (b["irrelevance"], a["irrelevance"]) == (1.0, 0.0)           # a false call shows up
    assert a["no_call_new"] is None and a["no_call_old"] == 0.0         # e is a promise-only case
    assert a["handoff"] == 1.0
