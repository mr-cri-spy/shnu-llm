#!/usr/bin/env python3
"""EXP-031: open-model baseline (docs/experiments/EXP-031.md). Scores an open chat model, as published and
without training, on the EXP-030 gate cases: BFCL v4 simple_python / multiple / irrelevance, the held-out
glaive + ToolACE + hand-off + distractor cases from the EXP-030 val split, and chat repetition on 200
oasst1/dolly val prompts. Replies are mapped back to the SHNU call format (shnu_llm.open_model) and judged
by the EXP-022 judge.

  SHNU_EXP_CONFIG=configs/exp030.json python scripts/run_exp031.py --sft <sft_exp030 dir> --bfcl <bfcl data> \
      --out runs/exp031 [--device cuda] [--limit N --smoke]

Output: <out>/exp031_result.json (every gate number and the verdict) and <out>/exp031_cases.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import open_model as OM  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.promise import promise_end  # noqa: E402
from shnu_llm.evaluation import repetition_metrics  # noqa: E402
import run_exp022 as R22  # noqa: E402  (EXP-030 cases, judge, error types and summaries)
from run_exp016 import load_jsonl, split_at_last_assistant  # noqa: E402
from run_exp021 import bfcl_cases  # noqa: E402

CONFIG = os.path.join(ROOT, "configs", "exp031.json")
EXP = json.load(open(CONFIG))


def load_model(repo: str, device: str, smoke: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(repo).to(device=device, dtype=dtype).eval()
    rev = None
    if not smoke:
        try:
            from huggingface_hub import model_info
            rev = model_info(repo).sha
        except Exception as e:  # recorded, and G0 fails without it
            print("revision lookup failed:", e, flush=True)
    return tok, model, rev


@torch.no_grad()
def generate(model, tok, prompts, max_new, batch, device, repetition_penalty=1.0):
    """Greedy replies, batched by prompt length. Returns [(text, new token ids, stopped)] in input order."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    eos = tok.eos_token_id
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, repetition_penalty=repetition_penalty, pad_token_id=tok.pad_token_id,
                             eos_token_id=eos)
        new = gen[:, enc["input_ids"].shape[1]:].tolist()
        for i, ids in zip(idx, new):
            stopped = eos in ids
            ids = ids[:ids.index(eos)] if stopped else [t for t in ids if t != tok.pad_token_id]
            out[i] = (tok.decode(ids, skip_special_tokens=True), ids, stopped)
    return out


def run_cases(model, tok, cases, a, with_prompts: bool = False):
    ev = EXP["eval"]
    n_new, limit = ev["tool_max_new_tokens"], ev["max_context_tokens"]
    keep, prompts, skipped = [], [], {}
    for c in cases:
        chat, tools = OM.to_chat(c["messages"])
        p = tok.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True)
        n = len(tok(p, add_special_tokens=False)["input_ids"])
        if n + n_new > limit:
            skipped[c["category"]] = skipped.get(c["category"], 0) + 1
            continue
        keep.append((c, n))
        prompts.append(p)
    rows, t0 = [], time.time()
    for (c, n), (raw, ids, _) in zip(keep, generate(model, tok, prompts, n_new, ev["batch"], a.device)):
        text = OM.from_reply(raw)
        rows.append({"id": c["id"], "category": c["category"], "is_call": TC.is_call(text),
                     "handoff": TC.is_handoff(text), "correct": R22.judge(c, text), "prompt_tokens": n,
                     "n_tools": c.get("n_tools"), "reply": text[:300], "raw_reply": raw[:300],
                     "error": R22.call_error(c, text)})
    print(f"cases {len(rows)} in {time.time() - t0:.0f}s", flush=True)
    if with_prompts:
        return rows, skipped, prompts
    return rows, skipped


def chat_repetition(model, tok, convs, a):
    ev = EXP["eval"]
    prompts, ids_ = [], []
    for c in convs:
        prompt, _ = split_at_last_assistant(c["messages"])
        chat, _ = OM.to_chat(prompt)
        prompts.append(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
        ids_.append(c["id"])
    res = generate(model, tok, prompts, ev["chat_max_new_tokens"], ev["batch"], a.device,
                   repetition_penalty=ev["chat_repetition_penalty"])
    fr = [repetition_metrics(ids)["repeated_ngram_frac"] for _, ids, _ in res]
    n = max(1, len(fr))
    samples = [{"id": i, "prompt": p[-300:], "reply": t} for i, p, (t, _, _) in list(zip(ids_, prompts, res))[:6]]
    return {"n": len(fr), "mean_repeated_ngram_frac": round(sum(fr) / n, 6),
            "stop_rate": round(sum(s for _, _, s in res) / n, 6)}, samples


def verdict(r: dict) -> dict:
    g = EXP["gates"]
    bf, ho = r["bfcl"]["by_category"], r["held_out"]["by_category"]
    acc = lambda d, k: (d.get(k) or {}).get("accuracy")  # noqa: E731
    m = bf.get("multiple") or {}
    mult_total = m.get("n", 0) + m.get("skipped", 0)
    calls = [k for k in ("glaive_call", "toolace_call") if (ho.get(k) or {}).get("n")]
    exact_n = sum(ho[k]["n"] for k in calls)
    exact = sum(ho[k]["accuracy"] * ho[k]["n"] for k in calls) / exact_n if exact_n else None
    false_ho = sum(ho[k]["handoff_rate"] * ho[k]["n"] for k in calls) / exact_n if exact_n else None
    i = r["integrity"]
    v = {"G0": bool(i["bfcl_files_ok"] and i["model_revision"] and i["cases_scored"] > 0),
         "G1": (acc(bf, "simple_python") or 0) >= g["G1_simple_min"],
         "G2": (acc(bf, "irrelevance") or 0) >= g["G2_irrelevance_min"],
         "G3": bool(mult_total and m.get("n", 0) / mult_total >= g["G3_multiple_fit_min"]
                    and (acc(bf, "multiple") or 0) >= g["G3_multiple_acc_min"]),
         "G4": (r["bfcl"]["call_precision"]["precision"] or 0) >= g["G4_call_precision_min"],
         "G5": bool(exact is not None and exact >= g["G5_exact_min"]
                    and (acc(ho, "glaive_no_call") or 0) >= g["G5_no_call_min"]
                    and (acc(ho, "handoff") or 0) >= g["G5_handoff_min"]
                    and false_ho is not None and false_ho <= g["G5_false_handoff_max"]),
         "G6": r["chat"]["mean_repeated_ngram_frac"] <= g["G6_chat_repetition_max"]}
    v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"))
    nc, pe = ho.get("glaive_no_call") or {}, ho.get("glaive_promise_end") or {}
    old_n = nc.get("n", 0) + pe.get("n", 0)
    v["numbers"] = {"multiple_fit": round(m.get("n", 0) / mult_total, 6) if mult_total else None,
                    "glaive_no_call_old_set": round(((nc.get("accuracy") or 0) * nc.get("n", 0)
                                                     + (pe.get("accuracy") or 0) * pe.get("n", 0)) / old_n, 6)
                    if old_n else None,
                    "held_out_exact": round(exact, 6) if exact is not None else None,
                    "false_handoff": round(false_ho, 6) if false_ho is not None else None}
    return v


def cases(a):
    """BFCL cases, held-out cases and chat prompts, as EXP-030 built them."""
    bfcl, bfcl_ok = bfcl_cases(a.bfcl, a.smoke)
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    held = R22.held_out_cases(val)
    if EXP["eval"].get("promise_split"):   # EXP-036: no-call cases whose reference is a promise with nothing after
        ends = {c["id"] for c in val if c["source"] == "glaive" and promise_end(c["messages"])}
        for c in held:
            if c["category"] == "glaive_no_call" and c["id"] in ends:
                c["category"] = "glaive_promise_end"
    chat_val = [c for c in val if c["source"] in ("oasst1", "dolly")][:EXP["eval"]["chat_cases"]]
    if a.limit:
        bfcl, held, chat_val = bfcl[:a.limit], held[:a.limit], chat_val[:a.limit]
    return bfcl, bfcl_ok, held, chat_val


def evaluate(model, tok, info: dict, a, eid: str = "exp031", extra: dict = None) -> dict:
    """The gate eval of a loaded model; writes <out>/<eid>_result.json and <eid>_cases.jsonl."""
    bfcl, bfcl_ok, held, chat_val = cases(a)
    os.makedirs(a.out, exist_ok=True)
    t1 = time.time()
    diag = EXP["eval"].get("diagnostics")
    bf_rows, bf_skip, bf_p = run_cases(model, tok, bfcl, a, with_prompts=True)
    ho_rows, ho_skip, ho_p = run_cases(model, tok, held, a, with_prompts=True)
    chat, chat_samples = chat_repetition(model, tok, chat_val, a)
    rev = info.get("revision")
    r = {"experiment": EXP["experiment"]["id"], "config": f"configs/{eid}.json", "model": info,
         "integrity": {"bfcl_files_ok": bfcl_ok, "model_revision": rev or (a.smoke and "smoke"),
                       "cases_scored": len(bf_rows) + len(ho_rows), "eval_wall_s": round(time.time() - t1, 1)},
         "bfcl": {"by_category": R22.summary(bf_rows, bf_skip), "call_precision": R22.call_precision(bf_rows)},
         "held_out": {"by_category": R22.summary(ho_rows, ho_skip), "distract_by_tools": R22.distract_by_len(ho_rows)},
         "errors_by_category": {"bfcl": R22.error_counts(bf_rows), "held_out": R22.error_counts(ho_rows)},
         "chat": chat, "samples": {"chat": chat_samples}}
    if diag:
        import diag_threshold as D        # EXP-036: reported, never gated
        by_id = {c["id"]: c for c in list(bfcl) + list(held)}
        d = {"disagreements": D.disagreements(ho_rows, by_id)}
        print("DISAGREE", json.dumps(d["disagreements"])[:60000], flush=True)
        d["sweep"] = D.run(model, tok, list(zip(bf_p + ho_p, bf_rows + ho_rows)), by_id, R22.judge, OM.from_reply,
                           generate, EXP["eval"]["batch"], a.device, EXP["eval"]["tool_max_new_tokens"], EXP["gates"])
        r["diagnostics"] = d
    r.update(extra or {})
    r["verdict"] = verdict(r)
    json.dump(r, open(os.path.join(a.out, f"{eid}_result.json"), "w"), indent=1)
    with open(os.path.join(a.out, f"{eid}_cases.jsonl"), "w") as f:
        for row in bf_rows + ho_rows:
            f.write(json.dumps(row) + "\n")
    print("MODEL", json.dumps(r["model"]), flush=True)
    print("BFCL", json.dumps(r["bfcl"]), flush=True)
    print("HELD_OUT", json.dumps(r["held_out"]), flush=True)
    print("CHAT", json.dumps(chat), flush=True)
    print("ERRORS", json.dumps(r["errors_by_category"]), flush=True)
    print("VERDICT", json.dumps(r["verdict"]), flush=True)
    return r


def run(a) -> dict:
    repo = a.model or EXP["model"]["repo"]
    tok, model, rev = load_model(repo, a.device, a.smoke)
    return evaluate(model, tok, {"repo": repo, "revision": rev, "license": EXP["model"]["license"]}, a)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True, help="the EXP-030 data build (val.jsonl)")
    ap.add_argument("--bfcl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="override the registered repo (smoke tests only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    if (a.limit or a.model) and not a.smoke:
        raise SystemExit("--limit and --model are for --smoke runs only")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
