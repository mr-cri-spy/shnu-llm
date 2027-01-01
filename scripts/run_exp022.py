#!/usr/bin/env python3
"""EXP-022: Handoff (docs/experiments/EXP-022.md). Fine-tunes a copy of SHNU GPT at 1024 tokens (RoPE
position interpolation) on the EXP-022 mix, then runs its gate eval on BFCL v4 and held-out cases.

  python scripts/run_exp022.py --sft-ckpt exp016_sft.pt --tokenizer shnu_bpe.json --sft sft_exp022 \
      --bfcl <bfcl_eval/data> --fineweb <fineweb_shards> --out runs/exp022 [--device cuda] [--baseline]
  ... --smoke   # any checkpoint, no version / hash checks, for tests

exp016_sft.pt is only read. The new weights go to <out>/exp022_handoff.pt (version tag exp022-handoff);
<out>/exp022_result.json holds every number the gates use and the verdict; <out>/exp022_cases.jsonl
holds every scored case.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import shnu_llm as S  # noqa: E402
from shnu_llm import gatekeeper as GK  # noqa: E402
from shnu_llm import guided as GD  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.sft import render_prompt  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402
from run_exp016 import _greedy, chat_repetition, examples, first_turn, load_jsonl, sha256  # noqa: E402
from run_exp021 import bfcl_cases  # noqa: E402

from prepare_sft_exp022 import CONFIG, EXP, toolace_ok  # noqa: E402  (one config for build and run; EXP-023 sets SHNU_EXP_CONFIG)
EID = EXP["experiment"]["id"].lower().replace("-", "")          # "exp022" or "exp023": output file names
BFCL_CATS = ("simple_python", "multiple", "irrelevance")
NOT_A_CALL = ("glaive_no_call", "irrelevance", "handoff", "glaive_promise_end")   # the last: EXP-036, reported only


def load_subject(path: str, smoke: bool, block_size=None, rope_scale=None):
    """exp016_sft.pt as saved (block 512, rope_scale 1), or with the EXP-022 context overrides."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(ck["config"])
    tag = c.pop("version", None)
    if not smoke and tag != EXP["subject"]["required_version_tag"]:
        raise SystemExit(f"{path}: version tag {tag!r}, expected {EXP['subject']['required_version_tag']!r}")
    cfg = S.ShnuConfig(**{k: v for k, v in c.items() if k in S.ShnuConfig.__dataclass_fields__})
    cfg.dropout = 0.0
    if block_size:
        cfg.block_size = block_size
    if rope_scale:
        cfg.rope_scale = rope_scale
    m = S.ShnuLM(cfg)
    m.load_state_dict(ck["model"])
    return cfg, m


def held_out_cases(val):
    """In-distribution cases from the val split: first-turn calls and no-calls (glaive, toolace),
    hand-off cases and distractor cases."""
    out = []
    for c in val:
        src, msgs = c["source"], c["messages"]
        if not msgs or msgs[0]["role"] != "system":
            continue
        if src in ("glaive", "toolace"):
            for want in (True, False):
                r = first_turn(msgs, want)
                if r and (want or src == "glaive"):
                    out.append({"id": c["id"], "category": f"{src}_call" if want else "glaive_no_call",
                                "messages": r[0], "reference": r[1]})
        elif src.endswith("_handoff") or src.endswith("_distract"):
            out.append({"id": c["id"], "category": "handoff" if src.endswith("_handoff") else "distract",
                        "messages": msgs[:-1], "reference": msgs[-1]["content"], "n_tools": c.get("n_tools")})
    return out


def call_error(case: dict, text: str) -> str:
    """Why a reply missed (reported, not gated; EXP-024). "ok" when ``judge`` holds. For call categories:
    "no_call", "handoff", "unclosed" (a call opened but not closed within the token cap), "unparsed",
    "wrong_name", "missing_args", "extra_args" or "wrong_values". For not-a-call categories: "called"."""
    if judge(case, text):
        return "ok"
    cat = case["category"]
    if cat in NOT_A_CALL:
        return "called"
    if TC.is_handoff(text):
        return "handoff"
    if not TC.is_call(text):
        return "no_call"
    if TC.CLOSE not in text:
        return "unclosed"
    p = TC.parse_call(text)
    if p is None:
        return "unparsed"
    if cat in ("glaive_call", "toolace_call", "distract"):
        ref = TC.parse_call(case["reference"]) or {}
        name, want, opt = ref.get("name"), set((ref.get("arguments") or {})), set()
    else:
        gt = case.get("answer") or []
        name, spec = None, {}
        if len(gt) == 1 and isinstance(gt[0], dict) and len(gt[0]) == 1:
            (name, spec), = gt[0].items()
        spec = spec if isinstance(spec, dict) else {}
        want = set(spec)
        opt = {k for k, v in spec.items() if isinstance(v, list) and "" in v}
    if p["name"] != name:
        return "wrong_name"
    got = set(p["arguments"])
    if (want - opt) - got:
        return "missing_args"
    if got - want:
        return "extra_args"
    return "wrong_values"


def error_counts(rows) -> dict:
    out = {}
    for r in rows:
        if "error" in r:
            d = out.setdefault(r["category"], {})
            d[r["error"]] = d.get(r["error"], 0) + 1
    return out


def judge(case: dict, text: str) -> bool:
    cat = case["category"]
    if cat in NOT_A_CALL:
        return not TC.is_call(text)
    p = TC.parse_call(text)
    if cat in ("glaive_call", "toolace_call", "distract"):
        return p is not None and p == TC.parse_call(case["reference"])
    return GK.ast_match(p, case["answer"])


def guided_on() -> bool:
    """EXP-025: calls decoded against the listed schemas (shnu_llm.guided); older configs decode freely.
    EXP-026 ("guided_copy"): the same, and string values may also be copied from the user's request."""
    return EXP["eval"].get("call_decoding") in ("guided", "guided_copy")


def last_user(messages) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


@torch.no_grad()
def run_cases(model, tok, cases, device, block):
    dec = {"route_penalty": EXP["eval"]["route_penalty"]}
    n_new = EXP["eval"]["tool_max_new_tokens"]
    bos = tok.token_to_id("<bos>")
    probe = TC.probe_len(tok)
    gd = (GD.GuidedDecoder(model, tok, device, n_new, batch=16,
                           copy_values=EXP["eval"].get("call_decoding") == "guided_copy",
                           name_mean=EXP["eval"].get("name_scoring", "sum") == "mean",
                           prefix_cache=bool(EXP["eval"].get("prefix_cache", False))) if guided_on() else None)
    done, skipped = [], {}
    t0 = time.time()
    for i, c in enumerate(cases):
        if i and i % 200 == 0:  # progress only; the results are printed at the end
            print(f"cases {i}/{len(cases)} {time.time() - t0:.0f}s", flush=True)
        prompt = [bos] + tok.encode(render_prompt(c["messages"])).ids
        if len(prompt) + n_new > block:
            skipped[c["category"]] = skipped.get(c["category"], 0) + 1
            continue
        out, _ = _greedy(model, tok, c["messages"], n_new, device, dec)
        text = plain = tok.decode(out)
        tools = TC.tools_from_system(c["messages"][0]["content"]) if c["messages"][0]["role"] == "system" else None
        if gd is not None and TC.is_call(plain) and tools:
            text = gd.call(prompt, tools, copy_from=last_user(c["messages"]))
            out = tok.encode(text).ids
        call = TC.is_call(text)
        probs = GK.score_reply(model, prompt, out, GK.decision_span(out, call, probe), device)
        row = {"id": c["id"], "category": c["category"], "is_call": call, "handoff": TC.is_handoff(text),
               "correct": judge(c, text), "prompt_tokens": len(prompt), "n_tools": c.get("n_tools"),
               "scores": GK.span_scores(probs), "reply": text[:300], "error": call_error(c, text),
               "ref_tokens": len(tok.encode(c["reference"]).ids) if c.get("reference") else None}
        if gd is not None:
            row.update({"plain_reply": plain[:300], "plain_correct": judge(c, plain), "plain_error": call_error(c, plain),
                        "plain_is_call": TC.is_call(plain)})
        done.append(row)
    return done, skipped


def plain_view(rows):
    """The same rows as free (EXP-023) decoding scored them: reported next to the guided numbers."""
    return [dict(r, correct=r["plain_correct"], error=r["plain_error"], is_call=r["plain_is_call"])
            for r in rows if "plain_correct" in r]


def summary(rows, skipped):
    by = {}
    for r in rows:
        b = by.setdefault(r["category"], {"n": 0, "correct": 0, "calls": 0, "handoffs": 0})
        b["n"] += 1
        b["correct"] += r["correct"]
        b["calls"] += r["is_call"]
        b["handoffs"] += r["handoff"]
    out = {}
    for k, b in by.items():
        n = b["n"]
        out[k] = {"n": n, "skipped": skipped.get(k, 0), "accuracy": round(b["correct"] / n, 6),
                  "call_rate": round(b["calls"] / n, 6), "handoff_rate": round(b["handoffs"] / n, 6)}
    for k, v in skipped.items():
        out.setdefault(k, {"n": 0, "skipped": v, "accuracy": None, "call_rate": None, "handoff_rate": None})
    return out


def call_precision(rows):
    calls = [r for r in rows if r["is_call"]]
    return {"calls": len(calls), "correct_calls": sum(r["correct"] for r in calls),
            "precision": round(sum(r["correct"] for r in calls) / len(calls), 6) if calls else None}


def distract_by_len(rows):
    out = {}
    for r in rows:
        if r["category"] == "distract" and r.get("n_tools"):
            k = "2-4" if r["n_tools"] <= 4 else ("5-7" if r["n_tools"] <= 7 else "8+")
            b = out.setdefault(k, [0, 0])
            b[0] += r["correct"]
            b[1] += 1
    return {k: {"n": n, "exact": round(c / n, 6)} for k, (c, n) in out.items()}


def verdict(r: dict) -> dict:
    g = EXP["gates"]
    bf, ho = r["bfcl"]["by_category"], r["held_out"]["by_category"]
    acc = lambda d, k: (d.get(k) or {}).get("accuracy")  # noqa: E731
    mult_n = (bf.get("multiple") or {}).get("n", 0)
    mult_total = mult_n + (bf.get("multiple") or {}).get("skipped", 0)
    calls = [k for k in ("glaive_call", "toolace_call") if (ho.get(k) or {}).get("n")]
    exact_n = sum(ho[k]["n"] for k in calls)
    exact = sum(ho[k]["accuracy"] * ho[k]["n"] for k in calls) / exact_n if exact_n else None
    false_ho = sum(ho[k]["handoff_rate"] * ho[k]["n"] for k in calls) / exact_n if exact_n else None
    i = r["integrity"]
    v = {"G0": bool(i["subject_unchanged"] and i["bfcl_files_ok"] and i["leaking_train_rows"] == 0
                    and i["steps_done"] == i["steps_planned"] and i["all_losses_finite"] and i["toolace_keep_ok"]),
         "G1": (acc(bf, "simple_python") or 0) >= g["G1_simple_min"],
         "G2": (acc(bf, "irrelevance") or 0) >= g["G2_irrelevance_min"],
         "G3": bool(mult_total and mult_n / mult_total >= g["G3_multiple_fit_min"]
                    and (acc(bf, "multiple") or 0) >= g["G3_multiple_acc_min"]),
         "G4": (r["bfcl"]["call_precision"]["precision"] or 0) >= g["G4_call_precision_min"],
         "G5": bool(exact is not None and exact >= g["G5_exact_min"]
                    and (acc(ho, "glaive_no_call") or 0) >= g["G5_no_call_min"]
                    and (acc(ho, "handoff") or 0) >= g["G5_handoff_min"]
                    and false_ho is not None and false_ho <= g["G5_false_handoff_max"]),
         "G6": bool(r["chat"]["mean_repeated_ngram_frac"] <= g["G6_chat_repetition_max"]
                    and r["fineweb_bpb_512"]["exp022"] <= r["fineweb_bpb_512"]["exp016"] + g["G6_bpb_forgetting_max"])}
    v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3", "G4", "G5", "G6"))
    v["numbers"] = {"multiple_fit": round(mult_n / mult_total, 6) if mult_total else None,
                    "held_out_exact": round(exact, 6) if exact is not None else None,
                    "false_handoff": round(false_ho, 6) if false_ho is not None else None}
    return v


def bpb_512(model, a, tb):
    from eval_exp010 import fineweb_bpb
    return fineweb_bpb(model, SimpleNamespace(block_size=a.window_tokens), a.fineweb, tb, a.windows, a.device)["bpb"]


def run(a) -> dict:
    from eval_exp010 import token_byte_lengths
    tr = EXP["train"]
    tok = load_tokenizer(a.tokenizer)
    pad_id = tok.token_to_id("<pad>")
    tb = token_byte_lengths(tok)
    before = sha256(a.sft_ckpt)
    stats_p = os.path.join(a.sft, "stats.json")
    dstats = json.load(open(stats_p)) if os.path.exists(stats_p) else {}
    bfcl, bfcl_ok = bfcl_cases(a.bfcl, a.smoke)
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    held = held_out_cases(val)
    if a.limit:
        bfcl, held = bfcl[:a.limit], held[:a.limit]
    # 1. the subject as it is (512, no interpolation): FineWeb BPB and, if asked, the BFCL baseline
    cfg0, m0 = load_subject(a.sft_ckpt, a.smoke)
    m0.to(a.device).eval()
    bpb0 = bpb_512(m0, a, tb)
    base_rows = base_skip = None
    if a.baseline:
        base_rows, base_skip = run_cases(m0, tok, bfcl, a.device, cfg0.block_size)
    del m0
    # 2. the copy at 1024 tokens with position interpolation, fine-tuned (EXP-025: or an earlier run's
    #    fine-tuned copy, read only, when --trained-ckpt is given and its version tag is the registered one)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.trained_ckpt:
        want = EXP["trained"]["required_version_tag"]
        ck = torch.load(a.trained_ckpt, map_location="cpu", weights_only=False)
        tag = ck["config"].get("version")
        if not a.smoke and tag != want:
            raise SystemExit(f"{a.trained_ckpt}: version tag {tag!r}, expected {want!r}")
        c = {k: v for k, v in ck["config"].items() if k in S.ShnuConfig.__dataclass_fields__}
        cfg = S.ShnuConfig(**c)
        cfg.dropout = 0.0
        model = S.ShnuLM(cfg)
        model.load_state_dict(ck["model"])
        model.to(a.device)
        log = {"steps": ck.get("step"), "ce": [0.0] * int(ck.get("step") or 0), "reused": a.trained_ckpt,
               "reused_sha256": sha256(a.trained_ckpt)}
        del ck
    else:
        cfg, model = load_subject(a.sft_ckpt, a.smoke, EXP["model"]["block_size"], EXP["model"]["rope_scale"])
        train = examples(tok, load_jsonl(os.path.join(a.sft, "train.jsonl")), cfg.block_size)
        model.to(a.device)
        log = sft_exp.train_arm(model, train, jepa_lambda=0.0, jepa_k=0, epochs=tr["epochs"],
                                batch=tr["batch_conversations"], lr=tr["lr"], warmup=tr["warmup_steps"],
                                min_ratio=tr["min_lr_ratio"], weight_decay=tr["weight_decay"],
                                betas=(tr["beta1"], tr["beta2"]), clip=tr["grad_clip"], seed=tr["seed"], pad_id=pad_id,
                                pred_id=pad_id, device=a.device,
                                fp16=tr["dtype"] == "float16" and a.device.startswith("cuda"), accum=tr["accum"])
        torch.save({"model": model.state_dict(), "config": dict(cfg.__dict__, version=EXP["output"]["version_tag"]),
                    "step": log["steps"], "exp022": {"subject_sha256": before}},
                   os.path.join(a.out, EXP["output"]["file"]))
    train_s = time.time() - t0
    model.eval()
    # 3. gate eval
    t1 = time.time()
    bf_rows, bf_skip = run_cases(model, tok, bfcl, a.device, cfg.block_size)
    ho_rows, ho_skip = run_cases(model, tok, held, a.device, cfg.block_size)
    chat_val = [c for c in val if c["source"] in ("oasst1", "dolly")][:EXP["eval"]["chat_cases"]]
    chat, chat_samples = chat_repetition(model, tok, chat_val, EXP["eval"]["chat_max_new_tokens"], a.device,
                                         dec={"route_penalty": EXP["eval"]["route_penalty"]})
    bpb1 = bpb_512(model, a, tb)
    after = sha256(a.sft_ckpt)
    trained_after = sha256(a.trained_ckpt) if a.trained_ckpt else None
    leak = (dstats.get("leakage") or {}).get("train_leaking_after_filter", 0 if a.smoke else None)
    ta = (dstats.get("sources") or {}).get("toolace") or {}
    r = {"experiment": EXP["experiment"]["id"], "config": os.path.relpath(CONFIG, ROOT) if os.path.isabs(CONFIG) else CONFIG,
         "subject": {"path": a.sft_ckpt, "sha256_before": before, "sha256_after": after},
         "data": dstats,
         "integrity": {"subject_unchanged": before == after and (not a.trained_ckpt or trained_after == log["reused_sha256"]),
                       "bfcl_files_ok": bfcl_ok,
                       "leaking_train_rows": leak,
                       "toolace_keep_ok": a.smoke or toolace_ok(ta, EXP["data"])[0],
                       "steps_planned": log["steps"], "steps_done": len(log["ce"]), "all_losses_finite": True,
                       "train_wall_s": round(train_s, 1), "eval_wall_s": round(time.time() - t1, 1)},
         "bfcl": {"by_category": summary(bf_rows, bf_skip), "call_precision": call_precision(bf_rows)},
         "held_out": {"by_category": summary(ho_rows, ho_skip), "distract_by_tools": distract_by_len(ho_rows)},
         "errors_by_category": {"bfcl": error_counts(bf_rows), "held_out": error_counts(ho_rows),
                                "baseline_bfcl": error_counts(base_rows or [])},
         "chat": chat, "fineweb_bpb_512": {"exp016": bpb0, "exp022": bpb1},
         "baseline_exp016_512": None if base_rows is None else
         {"by_category": summary(base_rows, base_skip), "call_precision": call_precision(base_rows)},
         "samples": {"chat": chat_samples},
         "loss_log_every_50": [] if a.trained_ckpt else log["ce"][::50]}
    if a.trained_ckpt:
        r["trained"] = {"path": a.trained_ckpt, "sha256": log["reused_sha256"], "step": log["steps"]}
    if guided_on():
        pb, ph = plain_view(bf_rows), plain_view(ho_rows)
        r["plain_decoding"] = {"bfcl": {"by_category": summary(pb, bf_skip), "call_precision": call_precision(pb)},
                               "held_out": {"by_category": summary(ph, ho_skip)},
                               "errors_by_category": {"bfcl": error_counts(pb), "held_out": error_counts(ph)}}
    r["verdict"] = verdict(r)
    json.dump(r, open(os.path.join(a.out, f"{EID}_result.json"), "w"), indent=1)
    with open(os.path.join(a.out, f"{EID}_cases.jsonl"), "w") as f:
        for row in bf_rows + ho_rows:
            f.write(json.dumps(row) + "\n")
    print("BFCL", json.dumps(r["bfcl"]), flush=True)
    print("HELD_OUT", json.dumps(r["held_out"]), flush=True)
    print("BASELINE", json.dumps(r["baseline_exp016_512"]), flush=True)
    print("CHAT", json.dumps(chat), "BPB", json.dumps(r["fineweb_bpb_512"]), flush=True)
    print("ERRORS", json.dumps(r["errors_by_category"]), flush=True)
    if "plain_decoding" in r:
        print("PLAIN", json.dumps(r["plain_decoding"]), flush=True)
    print("VERDICT", json.dumps(r["verdict"]), flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--bfcl", required=True)
    ap.add_argument("--fineweb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=EXP["eval"]["fineweb_val_windows"])
    ap.add_argument("--window-tokens", type=int, default=EXP["eval"]["fineweb_window_tokens"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--baseline", action="store_true", help="also score exp016_sft at 512 tokens on BFCL")
    ap.add_argument("--limit", type=int, default=0, help="cap cases per source (smoke tests only)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trained-ckpt", help="EXP-025: evaluate this fine-tuned copy (read only) instead of training")
    a = ap.parse_args(argv)
    if a.trained_ckpt and "trained" not in EXP:
        raise SystemExit("--trained-ckpt needs a config with a registered 'trained' checkpoint")
    if (a.limit or a.window_tokens != EXP["eval"]["fineweb_window_tokens"]) and not a.smoke:
        raise SystemExit("--limit and --window-tokens are for --smoke runs only")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
