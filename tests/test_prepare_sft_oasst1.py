"""prepare_sft_oasst1: best-ranked thread walk, filters, fit at turn boundaries only."""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm.tokenizer import train_tokenizer, load_tokenizer  # noqa: E402

spec = importlib.util.spec_from_file_location("p", os.path.join(ROOT, "scripts", "prepare_sft_oasst1.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def row(mid, parent, role, text, rank=None, lang="en", deleted=False, review=True):
    return {"message_id": mid, "parent_id": parent, "role": role, "text": text, "rank": rank,
            "lang": lang, "deleted": deleted, "review_result": review}


ROWS = [
    row("r1", None, "prompter", "What is rain?"),
    row("a1", "r1", "assistant", "Water falling from clouds.", rank=0),
    row("a2", "r1", "assistant", "Bad answer.", rank=1),
    row("p2", "a1", "prompter", "Why does it fall?"),
    row("a3", "p2", "assistant", "Gravity pulls the drops down. " * 40, rank=0),   # long final turn
    row("r2", None, "prompter", "Hola", lang="es"),
    row("a4", "r2", "assistant", "Hola!", rank=0),
    row("r3", None, "prompter", "Deleted root", deleted=True),
    row("r4", None, "prompter", "Hi"),
    row("a5", "r4", "assistant", "x " * 600, rank=0),                               # never fits
]


def tok(tmp_path):
    p = str(tmp_path / "t.json")
    train_tokenizer(iter([r["text"] for r in ROWS] * 5 + ["### User:\n### Assistant:\n"]), 300, p)
    return load_tokenizer(p)


def test_best_threads_follow_rank_and_filter():
    th = {t["id"]: t for t in P.best_threads(ROWS)}
    assert set(th) == {"r1", "r4"}                      # Spanish and deleted roots excluded
    assert [m["content"] for m in th["r1"]["messages"][:2]] == ["What is rain?", "Water falling from clouds."]
    assert [m["role"] for m in th["r1"]["messages"]] == ["user", "assistant", "user", "assistant"]


def test_fit_cuts_only_at_turn_boundaries_and_drops_unfittable(tmp_path):
    t = tok(tmp_path)
    kept, st = P.build(ROWS, t, block_size=64)
    ids = {k["id"]: k for k in kept}
    assert "r4" not in ids and st["dropped_no_fitting_prefix"] == 1
    k = ids["r1"]
    assert k["n_turns"] == 2 and k["messages"][-1]["role"] == "assistant"   # cut before the long turn
    assert k["messages"][-1]["content"] == "Water falling from clouds."
    assert st["kept_but_cut_at_turn_boundary"] == 1 and k["n_tokens"] <= 64
