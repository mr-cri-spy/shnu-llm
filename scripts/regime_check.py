"""Why the tool-call model scores lower on CPU (/chat, e2e check) than in the GPU gate eval on the same cases.

Runs the same held-out cases (first N of each call category, as scripts/e2e_chat.py picks them) through the
tool-call model four ways and prints REGIME lines with the share each gets right:
  prod      - ToolCaller.decide: one prompt at a time, float32, promise guard on (what /chat does on CPU)
  noguard   - the same with the guard off
  batch32   - the gate eval's way: prompts batched 16 with left padding, float32, no guard
  bf16      - one prompt at a time in bfloat16, no guard (a cheaper CPU setting, closer to the GPU's half)
The GPU gate eval ran batched, float16, no guard (scripts/run_exp031.py on the exp036 branch).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

CATS = ("glaive_call", "distract", "toolace_call", "glaive_no_call", "handoff")


def batched(caller, prompts, batch=16):
    import torch
    tok, model = caller.tok, caller.model
    side = tok.padding_side
    tok.padding_side = "left"
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=caller.max_new, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                                     eos_token_id=tok.eos_token_id)
            for i, ids in zip(idx, gen[:, enc["input_ids"].shape[1]:].tolist()):
                eos = tok.eos_token_id
                ids = ids[:ids.index(eos)] if eos in ids else [t for t in ids if t != tok.pad_token_id]
                out[i] = tok.decode(ids, skip_special_tokens=True)
    finally:
        tok.padding_side = side
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tool-model", required=True)
    p.add_argument("--tool-revision")
    p.add_argument("--tool-adapter", required=True)
    p.add_argument("--sft", required=True)
    p.add_argument("--per-cat", type=int, default=40)
    p.add_argument("--all", action="store_true", help="also the guard-off, batched and bfloat16 runs")
    a = p.parse_args(argv)

    import torch
    import run_exp022 as R22
    from e2e_chat import pick
    from shnu_llm.open_model import from_reply, load_tool_caller, to_chat

    caller = load_tool_caller(a.tool_model, revision=a.tool_revision, adapter=a.tool_adapter, device="cpu")
    val = [json.loads(l) for l in open(os.path.join(a.sft, "val.jsonl"))]
    cases = [c for c in pick(R22.held_out_cases(val), a.per_cat) if c["category"] in CATS]
    prompts = []
    for c in cases:
        chat, tools = to_chat(c["messages"])
        prompts.append(caller.tok.apply_chat_template(chat, tools=tools, tokenize=False, add_generation_prompt=True))
    res = {}

    def score(name, replies):
        by = {}
        for c, r in zip(cases, replies):
            b = by.setdefault(c["category"], {"n": 0, "ok": 0, "handoff": 0, "errors": {}})
            b["n"] += 1
            ok = R22.judge(c, r)
            b["ok"] += ok
            b["handoff"] += r.strip() == "<handoff/>"
            if not ok:
                e = R22.call_error(c, r)
                b["errors"][e] = b["errors"].get(e, 0) + 1
        res[name] = by
        for k, v in by.items():
            print("REGIME", name, k, json.dumps(v), flush=True)
        return replies

    t0 = time.time()
    prod = score("prod", [caller.decide(c["messages"]) for c in cases])
    print(f"prod {time.time() - t0:.0f}s", flush=True)
    caller.promise_guard = False
    if not a.all:
        return 0
    t0 = time.time()
    noguard = score("noguard", [caller.decide(c["messages"]) for c in cases])
    print(f"noguard {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    b32 = score("batch32", [from_reply(r) for r in batched(caller, prompts)])
    print(f"batch32 {time.time() - t0:.0f}s", flush=True)
    caller.model = caller.model.to(torch.bfloat16)
    t0 = time.time()
    bf = score("bf16", [caller.decide(c["messages"]) for c in cases])
    print(f"bf16 {time.time() - t0:.0f}s", flush=True)
    for i, c in enumerate(cases):
        rs = {"prod": prod[i], "noguard": noguard[i], "batch32": b32[i], "bf16": bf[i]}
        oks = {k: bool(R22.judge(c, v)) for k, v in rs.items()}
        if len(set(oks.values())) > 1:
            print("REGIME_DIFF", json.dumps({"category": c["category"], "ok": oks,
                                             "replies": {k: v[:200] for k, v in rs.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
