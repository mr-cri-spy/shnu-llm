"""End-to-end check of /chat as users will reach it (launch check, not an experiment).

SHNU 125M writes every word; the tool-call model (open base + LoRA adapter, merged) only decides calls and
hand-offs. This starts the real HTTP server on localhost, sends held-out cases from the SFT val split over HTTP
(tools passed separately, as a client would), and scores what comes back with the same judge as the
experiments. Chat prompts without tools check that SHNU answers alone.

  python scripts/e2e_chat.py --bundle <SHNU bundle> --tool-model Qwen/Qwen2.5-0.5B-Instruct \
      --tool-revision <sha> --tool-adapter exp033_lora.pt --sft <sft_exp030 dir> --out runs/e2e [--per-cat 40]

Writes <out>/e2e_result.json and <out>/e2e_cases.jsonl. Exit code 0 when every request returned 200.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from shnu_llm import toolcall as TC  # noqa: E402


def post(url, body, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), time.time() - t


def split_tools(messages):
    """SHNU-rendered case -> (messages without the tool system turn, tools) as a client sends them."""
    first = messages[0]
    tools = TC.tools_from_system(first["content"]) if first["role"] == "system" else None
    return (messages[1:] if tools is not None else messages), tools


def pick(held, per_cat):
    out, seen = [], {}
    for c in held:
        k = c["category"]
        if seen.get(k, 0) < per_cat:
            out.append(c)
            seen[k] = seen.get(k, 0) + 1
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bundle")
    p.add_argument("--export")
    p.add_argument("--config", default="configs/v0.2.json")
    p.add_argument("--sft-ckpt", help="a SHNU checkpoint file (e.g. exp016_sft.pt) instead of --bundle/--export")
    p.add_argument("--tokenizer", help="shnu_bpe.json, with --sft-ckpt")
    p.add_argument("--tool-model", required=True)
    p.add_argument("--tool-revision")
    p.add_argument("--tool-adapter")
    p.add_argument("--tool-device", default="cuda")
    p.add_argument("--sft", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-cat", type=int, default=40)
    p.add_argument("--chat", type=int, default=40)
    a = p.parse_args(argv)

    from shnu_llm import cli
    from shnu_llm.open_model import load_tool_caller

    if a.sft_ckpt:
        import run_exp022 as R22
        from shnu_llm.tokenizer import load_tokenizer
        _, model = R22.load_subject(a.sft_ckpt, smoke=True)
        model.eval()
        tok = load_tokenizer(a.tokenizer)
    else:
        ns = argparse.Namespace(bundle=a.bundle, export=a.export, config=os.path.join(ROOT, a.config), hf_repo=None,
                                hf_revision=None, manifest_sha256=None, checkpoint=None)
        _, model, tok, _ = cli._bundle(ns)
    caller = load_tool_caller(a.tool_model, revision=a.tool_revision, adapter=a.tool_adapter, device=a.tool_device)
    val = [json.loads(l) for l in open(os.path.join(a.sft, "val.jsonl"))]
    res = run(model, tok, caller, val, a.per_cat, a.chat, a.out, a.tool_revision)
    return 0 if res["requests_not_200"] == 0 else 1


def run(model, tok, caller, val, per_cat, chat_n, out, tool_revision=None):
    import run_exp016 as R16
    import run_exp022 as R22
    from shnu_llm.evaluation import repetition_metrics
    from shnu_llm.server import Limits, make_server

    lim = Limits(max_body_bytes=64 * 1024, max_input_chars=4000, max_input_tokens=256, timeout_s=60.0)
    srv = make_server(model, tok, "127.0.0.1", 0, lim, model_label="shnu-125m", tool_caller=caller)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    cases = pick(R22.held_out_cases(val), per_cat)
    rows, by = [], {}
    for c in cases:
        msgs, tools = split_tools(c["messages"])
        code, r, dt = post(url + "/chat", dict({"messages": msgs, "max_new_tokens": 128}, **({"tools": tools} if tools is not None else {})))
        text = (r.get("message") or {}).get("content", "") if code == 200 else ""
        ok = code == 200 and R22.judge(c, text)
        direct = caller.decide(c["messages"]) if c["category"] != "chat" else None   # same model, no /chat path
        if direct is not None and not ok and R22.judge(c, direct):
            print("E2E_PATH_ONLY_MISS", json.dumps({"category": c["category"], "via_chat": text[:300],
                                                    "direct": direct[:300]}), flush=True)
        b = by.setdefault(c["category"], {"n": 0, "ok": 0, "status_not_200": 0, "route": {}, "latency_s": []})
        b["n"] += 1
        b["ok"] += ok
        b["direct_ok"] = b.get("direct_ok", 0) + bool(direct is not None and R22.judge(c, direct))
        b["status_not_200"] += code != 200
        b["route"][r.get("route", str(code))] = b["route"].get(r.get("route", str(code)), 0) + 1
        b["latency_s"].append(round(dt, 3))
        rows.append({"id": c["id"], "category": c["category"], "status": code, "route": r.get("route"),
                     "ok": ok, "reply": text[:400], "reference": c["reference"][:400], "latency_s": round(dt, 3),
                     "error": None if code == 200 else r.get("error")})

    chat = [c for c in val if c["source"] in ("oasst1", "dolly")][:chat_n]
    reps, chat_codes = [], {}
    for c in chat:
        prompt, _ = R16.split_at_last_assistant(c["messages"])
        code, r, dt = post(url + "/chat", {"messages": prompt, "max_new_tokens": 128})
        chat_codes[str(code)] = chat_codes.get(str(code), 0) + 1
        if code == 200:
            reps.append(repetition_metrics(tok.encode(r["message"]["content"]).ids)["repeated_ngram_frac"])
        rows.append({"id": c["id"], "category": "chat", "status": code, "route": r.get("route"),
                     "reply": (r.get("message") or {}).get("content", "")[:400], "latency_s": round(dt, 3),
                     "error": None if code == 200 else r.get("error")})
    srv.shutdown()

    for b in by.values():
        lat = sorted(b.pop("latency_s"))
        b["rate"] = round(b["ok"] / b["n"], 4) if b["n"] else None
        b["latency_p50_s"], b["latency_max_s"] = lat[len(lat) // 2], lat[-1]
    bad = sum(b["status_not_200"] for b in by.values()) + sum(v for k, v in chat_codes.items() if k != "200")
    res = {"kind": "e2e_chat", "tool_model": caller.label, "tool_revision": tool_revision, "by_category": by,
           "chat": {"n": len(chat), "status": chat_codes,
                    "mean_repeated_ngram_frac": round(sum(reps) / len(reps), 6) if reps else None},
           "requests_not_200": bad}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "e2e_result.json"), "w"), indent=1)
    with open(os.path.join(out, "e2e_cases.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(res, indent=1), flush=True)
    for r in [r for r in rows if r["category"] != "chat" and not r["ok"]][:20]:
        print("E2E_MISS", json.dumps({k: r[k] for k in ("category", "route", "status", "reply", "reference")})[:600],
              flush=True)
    for r in [r for r in rows if r["status"] != 200][:5]:
        print("E2E_NOT_200", json.dumps({k: r[k] for k in ("category", "status", "error")})[:300], flush=True)
    return res


if __name__ == "__main__":
    sys.exit(main())
