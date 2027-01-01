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
    assert ev.pop("diagnostics") and ev.pop("promise_split") and ev == E34["eval"]
    g, g34 = dict(E["gates"]), dict(E34["gates"])
    assert "without glaive_promise_end" in g.pop("G5") and g34.pop("G5") and g == g34   # same thresholds
    for k in ("model", "lora"):
        assert E[k] == E34[k], k
    d, d34 = (json.load(open(os.path.join(ROOT, "configs", f))) for f in ("exp036_data.json", "exp034_data.json"))
    assert d["data"].pop("drop_promise_endings") is True and d["data"] == d34["data"]
    doc = open(os.path.join(ROOT, E["experiment"]["registration"])).read()
    for x in ("REGISTERED, NOT RUN", "65,056", "never gated", "Kiran's yes", "odd half", "Amendment", "promise"):
        assert x in doc, x


def test_kernel():
    src = open(os.path.join(ROOT, "scripts/kaggle/exp036_kernel.py")).read()
    assert 'SHNU_OPEN_CONFIG="configs/exp036.json"' in src and 'SHNU_EXP_CONFIG="configs/exp036_data.json"' in src and "promise_endings_dropped" in src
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


def test_promise_end():
    from shnu_llm.promise import is_promise, promise_end
    from shnu_llm import toolcall as TC
    u = {"role": "user", "content": "What's 15% of $50?"}
    p = {"role": "assistant", "content": "Sure, let me calculate that for you."}
    assert is_promise(p["content"]) and promise_end([u, p])
    assert not promise_end([u, p, {"role": "assistant", "content": TC.format_call("tip", {"a": 1})}])
    assert not is_promise("Sure, which city do you mean?")             # a question is not a promise
    assert not is_promise("I'm sorry, but I can't book flights for you.")
    assert not promise_end([u, {"role": "assistant", "content": TC.format_call("tip", {"a": 1})}])


def test_promise_split_in_cases(tmp_path, monkeypatch):
    import run_exp031 as R31
    monkeypatch.setattr(R31, "EXP", E)          # as run_exp032 sets it from SHNU_OPEN_CONFIG
    from shnu_llm import toolcall as TC
    sys_m = {"role": "system", "content": TC.system_prompt([{"name": "tip", "parameters": {}}])}
    u = {"role": "user", "content": "Tip on $50?"}
    val = [{"id": "g1", "source": "glaive", "messages": [sys_m, u, {"role": "assistant", "content": "Sure, let me calculate that."}]},
           {"id": "g2", "source": "glaive", "messages": [sys_m, u, {"role": "assistant", "content": "I can't do that, sorry."}]}]
    with open(tmp_path / "val.jsonl", "w") as f:
        for v in val:
            f.write(json.dumps(v) + "\n")
    monkeypatch.setattr(R31, "bfcl_cases", lambda *a: ([], True))
    a = type("A", (), {"sft": str(tmp_path), "bfcl": "", "smoke": False, "limit": 0})()
    _, _, held, _ = R31.cases(a)
    assert {c["id"]: c["category"] for c in held} == {"g1": "glaive_promise_end", "g2": "glaive_no_call"}
    r = {"bfcl": {"by_category": {}, "call_precision": {"precision": 0}},
         "held_out": {"by_category": {"glaive_no_call": {"n": 3, "accuracy": 1.0},
                                      "glaive_promise_end": {"n": 1, "accuracy": 0.0}}},
         "integrity": {"bfcl_files_ok": True, "model_revision": "x", "cases_scored": 4},
         "chat": {"mean_repeated_ngram_frac": 0.0}}
    assert R31.verdict(r)["numbers"]["glaive_no_call_old_set"] == 0.75
