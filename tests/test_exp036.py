"""EXP-036: whole train split + call/no-call diagnostics (registration, kernel, diag_threshold logic)."""
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import diag_threshold as D  # noqa: E402

E = json.load(open(os.path.join(ROOT, "configs", "exp036.json")))
E34 = json.load(open(os.path.join(ROOT, "configs", "exp034.json")))


def test_registration_changes_only_the_sample():
    assert E["experiment"]["id"] == "EXP-036" and E["experiment"]["status"] == "REGISTERED, NOT RUN"
    a, b = dict(E["train"]), dict(E34["train"])
    assert (a.pop("conversations"), b.pop("conversations")) == (65056, 48000) and a == b
    ev = dict(E["eval"])
    assert ev.pop("diagnostics") and ev == E34["eval"]
    for k in ("model", "gates", "lora"):
        assert E[k] == E34[k], k
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "65,056", "never gated", "Kiran's yes", "odd half"):
        assert x in doc, x


def test_kernel():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp036_kernel.py")).read()
    assert 'SHNU_OPEN_CONFIG="configs/exp036.json"' in src and 'SHNU_EXP_CONFIG="configs/exp034_data.json"' in src
    assert 'OUT = "/kaggle/working/exp036"' in src and "EXP036 DONE" in src and "tests/test_exp036.py" in src


class _Tok:
    def convert_tokens_to_ids(self, t):
        return 1

    def __call__(self, ps, **kw):
        class B(dict):
            def to(self, d):
                return self
        return B(input_ids=torch.zeros(len(ps), 1, dtype=torch.long), prompts=ps)


class _Model:
    """Margin of a prompt = the number after 'm=' in it."""
    def __call__(self, input_ids=None, prompts=None):
        lg = torch.zeros(len(prompts), 3)
        for i, p in enumerate(prompts):
            lg[i, 1] = float(p.split("m=")[1])
        return type("O", (), {"logits": lg[:, None, :]})()


def test_sweep_picks_bias_on_odd_half_and_reports_even_half():
    ids = [f"c{i}" for i in range(40)]
    cases, pr = {}, []
    for i, cid in enumerate(ids):
        cat = "glaive_call" if i < 20 else "glaive_no_call"
        cases[cid] = {"id": cid, "category": cat, "reference": "x"}
        m = -1.0 if (cat == "glaive_call" and i % 4 == 0) else (2.0 if cat == "glaive_call" else -6.0)
        row = {"id": cid, "category": cat, "is_call": m > 0, "correct": (m > 0) == (cat == "glaive_call")}
        pr.append((f"p m={m}", row))
    judge = lambda c, t: c["category"] == "glaive_call"            # noqa: E731
    gen = lambda model, tok, ps, n, b, d: [("ok", [], True) for _ in ps]   # noqa: E731
    rep = D.run(_Model(), _Tok(), pr, cases, judge, lambda t: t, gen, 8, "cpu", 4, {})
    assert rep["chosen_b"] == 1.5 and rep["fit_half"][0.0]["exact"] < 1.0
    assert rep["eval_half_at_b"]["exact"] == 1.0 and rep["eval_half_at_b"]["no_call"] == 1.0
    assert rep["forced"] == 5                                       # the missed calls; no-calls at -6 are out of reach
