"""Promise guard (runtime, no retraining): when the tool model's reply promises to act ("Sure, let me calculate
that for you.") and makes no call, decode it again with "<tool_call>" forced as the first token.

Scored offline on a finished run: its <eid>_cases.jsonl gives every reply; only the replies the guard fires on
are decoded again (CPU is enough). Reports the gate numbers before and after, on the held-out cases (G5, with the
EXP-036 promise split) and on BFCL (irrelevance and call precision, so false calls cannot rise unseen).
Reported, never gated.

Usage: python scripts/guard_eval.py --sft <data dir> --bfcl <bfcl dir> --cases exp035_cases.jsonl
       --adapter exp035_lora.pt --out <dir> [--device cpu]
(SHNU_EXP_CONFIG=configs/exp030.json; the eval settings come from configs/exp035.json.)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.promise import is_promise, promise_end  # noqa: E402

CALLS = ("glaive_call", "toolace_call")


def fires(row) -> bool:
    """The guard's trigger: a promise, not a call and not a hand-off."""
    text = row.get("reply") or ""
    return not TC.is_call(text) and not TC.is_handoff(text) and is_promise(text)


def numbers(rows, ends=frozenset()):
    """Gate numbers from scored rows. ``ends``: ids of glaive no-call cases whose val chat ends on a promise."""
    def acc(pred):
        sel = [r for r in rows if pred(r)]
        return (round(sum(r["correct"] for r in sel) / len(sel), 4) if sel else None), len(sel)
    calls = [r for r in rows if r["category"] in CALLS]
    out = {}
    out["held_out_exact"], out["n_calls"] = acc(lambda r: r["category"] in CALLS)
    out["false_handoff"] = round(sum(r["handoff"] for r in calls) / len(calls), 4) if calls else None
    out["no_call_new"], out["n_no_call_new"] = acc(lambda r: r["category"] == "glaive_no_call" and r["id"] not in ends)
    out["no_call_old"], _ = acc(lambda r: r["category"] == "glaive_no_call")
    out["handoff"], _ = acc(lambda r: r["category"] == "handoff")
    for k in ("simple_python", "multiple", "irrelevance"):
        out[k], _ = acc(lambda r, k=k: r["category"] == k)
    bf = [r for r in rows if r["category"] in ("simple_python", "multiple", "irrelevance") and r["is_call"]]
    out["call_precision"] = round(sum(r["correct"] for r in bf) / len(bf), 4) if bf else None
    return out


def apply_guard(rows, cases_by_key, regenerate, judge, prompt_of):
    """Rows after the guard. ``regenerate(prompts) -> [shnu reply]`` decodes with the forced call token."""
    idx = [i for i, r in enumerate(rows) if fires(r) and (r["id"], r["category"]) in cases_by_key]
    cases = [cases_by_key[(rows[i]["id"], rows[i]["category"])] for i in idx]
    texts = regenerate([prompt_of(c) for c in cases])
    new = [dict(r) for r in rows]
    for i, c, t in zip(idx, cases, texts):
        new[i].update({"reply": t[:300], "is_call": TC.is_call(t), "handoff": TC.is_handoff(t),
                       "correct": judge(c, t), "guard": True})
    return new, idx


def main(argv=None) -> int:
    import torch
    import run_exp022 as R22
    import run_exp031 as R31
    from shnu_llm import lora as LO
    from shnu_llm import open_model as OM
    from run_exp016 import load_jsonl
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--bfcl", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config", default="configs/exp035.json")
    a = ap.parse_args(argv)
    a.smoke, a.limit = False, 0
    R31.EXP = json.load(open(os.path.join(ROOT, a.config)))
    ev = R31.EXP["eval"]
    bfcl, _, held, _ = R31.cases(a)
    by_key = {(c["id"], c["category"]): c for c in list(bfcl) + list(held)}
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    ends = frozenset(c["id"] for c in val if c["source"] == "glaive" and promise_end(c["messages"]))
    rows = [json.loads(line) for line in open(a.cases) if line.strip()]
    trig = [r for r in rows if fires(r)]
    by_cat = {}
    for r in trig:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
    print("GUARD fires on", len(trig), "replies:", json.dumps(by_cat), flush=True)

    tok, model, _ = R31.load_model(R31.EXP["model"]["repo"], a.device, True)
    ad = torch.load(a.adapter, map_location="cpu", weights_only=True)
    lc = ad["config"]
    LO.apply_lora(model, lc["target_modules"], lc["r"], lc["alpha"], 0.0)
    missing = set(n for n, _ in model.named_parameters() if n.endswith(("lora_A", "lora_B"))) ^ set(ad["lora"])
    if missing:
        print("adapter does not match the model:", sorted(missing)[:5], flush=True)
        return 3
    model.load_state_dict(ad["lora"], strict=False)
    model = LO.merge_lora(model).to(a.device).eval()

    def prompt_of(c):
        chat, tools = OM.to_chat(c["messages"])
        return tok.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True)

    def regenerate(prompts):
        t0 = time.time()
        res = R31.generate(model, tok, [p + "<tool_call>" for p in prompts], ev["tool_max_new_tokens"],
                           ev["batch"], a.device)
        print(f"regenerated {len(prompts)} in {time.time() - t0:.0f}s", flush=True)
        return [OM.from_reply("<tool_call>" + raw) for raw, _, _ in res]

    new, idx = apply_guard(rows, by_key, regenerate, R22.judge, prompt_of)
    before, after = numbers(rows, ends), numbers(new, ends)
    print("GUARD_BEFORE", json.dumps(before), flush=True)
    print("GUARD_AFTER", json.dumps(after), flush=True)
    changed = [(rows[i], new[i]) for i in idx]
    for o, n in changed[:8]:
        c = by_key[(o["id"], o["category"])]
        user = " ".join(m["content"] for m in c["messages"] if m["role"] == "user")[-160:]
        print(f"GUARD_EX [{o['category']}] {'OK' if n['correct'] else 'MISS'} USER: {' '.join(user.split())}\n"
              f"   WAS: {' '.join(o['reply'].split())[:140]}\n   NOW: {' '.join(n['reply'].split())[:180]}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"fires": by_cat, "before": before, "after": after}, open(os.path.join(a.out, "guard.json"), "w"),
              indent=1)
    with open(os.path.join(a.out, "guard_cases.jsonl"), "w") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
