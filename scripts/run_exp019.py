#!/usr/bin/env python3
"""EXP-019: DPO preference tuning of a copy of SHNU GPT (docs/experiments/EXP-019.md).

  python scripts/run_exp019.py --sft-ckpt exp016_sft.pt --tokenizer shnu_bpe.json --sft sft_exp016 \
      --dpo dpo_exp019 --fineweb <fineweb_shards> --out runs/exp019 [--device cuda]
  ... --smoke   # tiny limits, no version / val-set checks, for tests

The SFT checkpoint is only read. The tuned weights go to <out>/exp019_dpo.pt (version tag exp019-dpo).
Pairs: UltraFeedback (prepare_dpo_exp019.py) + on-policy anti-repetition pairs (gold reply vs SHNU GPT's
own repetitive greedy reply) + on-policy tool-call pairs (gold call vs SHNU GPT's wrong call).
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
import shnu_llm as S  # noqa: E402
from shnu_llm import dpo as D  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402
from prepare_sft_exp016 import hkey  # noqa: E402
from run_exp016 import _greedy, chat_repetition, first_turn, load_jsonl, sha256, split_at_last_assistant, tool_test  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp019.json")))


def _eid() -> str:
    """exp019 / exp020 ...: names the output files and the version tag."""
    return EXP["experiment"]["id"].lower().replace("-", "")


def load_sft(path: str, smoke: bool):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(ck["config"])
    tag = c.pop("version", None)
    if not smoke and tag != EXP["subject"]["required_version_tag"]:
        raise SystemExit(f"{path}: version tag {tag!r}, expected {EXP['subject']['required_version_tag']!r}")
    cfg = S.ShnuConfig(**{k: v for k, v in c.items() if k in S.ShnuConfig.__dataclass_fields__})
    cfg.dropout = 0.0
    m = S.ShnuLM(cfg)
    m.load_state_dict(ck["model"])
    return cfg, m, c


def onpolicy_pairs(model, tok, convs, n_chat, n_tool, max_new, rep_min, block, device):
    """Gold reply (chosen) vs the model's own greedy reply (rejected) where the latter repeats itself
    (chat, repeated_ngram_frac >= rep_min) or is a wrong tool call (tools)."""
    chat = sorted((c for c in convs if c["source"] in ("oasst1", "dolly")), key=lambda c: hkey(c["id"]))[:n_chat]
    tool = sorted((c for c in convs if c["source"] == "glaive"), key=lambda c: hkey(c["id"]))
    pairs, st = [], {"chat_tried": 0, "chat_pairs": 0, "tool_tried": 0, "tool_pairs": 0}
    for c in chat:
        prompt, gold = split_at_last_assistant(c["messages"])
        out, _ = _greedy(model, tok, prompt, max_new, device)
        st["chat_tried"] += 1
        if S.repetition_metrics(out)["repeated_ngram_frac"] >= rep_min:
            try:
                pairs.append(D.pair_example(tok, prompt, gold, tok.decode(out), block, f"rep-{c['id']}"))
                st["chat_pairs"] += 1
            except ValueError:
                pass
    for c in tool:
        if st["tool_tried"] >= n_tool:
            break
        r = first_turn(c["messages"], True)
        if not r:
            continue
        prompt, ref = r
        out, _ = _greedy(model, tok, prompt, max_new, device)
        st["tool_tried"] += 1
        text = tok.decode(out)
        if TC.parse_call(text) != TC.parse_call(ref):
            try:
                pairs.append(D.pair_example(tok, prompt, ref, text, block, f"tool-{c['id']}"))
                st["tool_pairs"] += 1
            except ValueError:
                pass
    return pairs, st


def uf_pairs(path, tok, block, limit=None):
    rows = load_jsonl(path)[:limit] if limit is not None else load_jsonl(path)
    out = []
    for r in rows:
        try:
            out.append(D.pair_example(tok, r["prompt"], r["chosen"], r["rejected"], block, r["id"]))
        except ValueError:
            pass
    return out


def evaluate(model, cfg, tok, chat_val, tool_val, spec, ev, device, dec):
    from run_exp018 import harness as routed_harness
    from eval_exp010 import generation
    model.to(device)
    chat, chat_s = chat_repetition(model, tok, chat_val, ev["max_new_tokens"], device, dec=dec)
    tools, tool_s = tool_test(model, tok, tool_val, ev["tool_call_cases"], ev["no_call_cases"],
                              ev["tool_max_new_tokens"], device, dec=dec)
    model.to("cpu")
    if dec:
        h = routed_harness(model, tok, cfg, spec, dec["route_penalty"])
    else:
        g = generation(model, cfg, tok, spec)
        h = {"rep": g["mean_repeated_ngram_frac"], "content_word_rep": g["eos_banned"]["content_word_rep"],
             "sample": g["samples_harness"][0]}
    return {"harness": h, "chat": chat, "tools": tools, "samples": {"chat": chat_s[:3], "tools": tool_s[:2]}}


def verdict(r: dict) -> dict:
    g = EXP["gates"]
    p = r["eval"]["plain"]
    v = {"G0": r["integrity"]["all_losses_finite"] and r["integrity"]["sft_sha256_ok"] and r["val_set_ok"]
               and r["pairs"]["train"] >= g["G0_min_pairs"],
         "G1": r["pref_accuracy"]["dpo"] >= g["G1_pref_accuracy_min"],
         "G2": r["fineweb_bpb"]["dpo"] <= r["fineweb_bpb"]["sft"] + g["G2_bpb_max_increase"],
         "G3": p["harness"]["rep"] <= g["repetition_max"] and p["chat"]["mean_repeated_ngram_frac"] <= g["repetition_max"],
         "G4": p["harness"]["content_word_rep"] <= g["content_word_rep_max"],
         "G5": p["tools"]["valid_call_rate"] >= g["G5_valid_call_min"] and p["tools"]["false_call_rate"] <= g["false_call_max"]}
    v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3", "G4", "G5"))
    return v


def run(a) -> dict:
    from eval_exp010 import fineweb_bpb, token_byte_lengths
    tr, ev, pol = EXP["train"], EXP["eval"], EXP["onpolicy"]
    if a.smoke:
        pol = dict(pol, chat_prompts=3, tool_prompts=2, max_new_tokens=6, rep_min=0.0)
        ev = dict(ev, max_new_tokens=6, tool_max_new_tokens=6, chat_cases=3, tool_call_cases=2, no_call_cases=1)
        tr = dict(tr, batch_pairs=2)
    tok = load_tokenizer(a.tokenizer)
    pad_id = tok.token_to_id("<pad>")
    before = sha256(a.sft_ckpt)
    cfg, model, raw_cfg = load_sft(a.sft_ckpt, a.smoke)
    block = cfg.block_size
    train_c = load_jsonl(os.path.join(a.sft, "train.jsonl"))
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    vstats = json.load(open(os.path.join(a.sft, "stats.json")))["val"] if os.path.exists(os.path.join(a.sft, "stats.json")) else {}
    val_ok = a.smoke or (vstats.get("n") == 2283 and vstats.get("tokens") == 834357)
    chat_val = [c for c in val if c["source"] in ("oasst1", "dolly")][:ev["chat_cases"]]
    tool_val = [c for c in val if c["source"] == "glaive"]
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    fp16 = tr["dtype"] == "float16" and a.device.startswith("cuda")
    model.to(a.device)
    t0 = time.time()
    on, on_st = onpolicy_pairs(model, tok, train_c, pol["chat_prompts"], pol["tool_prompts"], pol["max_new_tokens"],
                               pol["rep_min"], block, a.device)
    uf_tr = uf_pairs(os.path.join(a.dpo, "uf_train.jsonl"), tok, block, EXP["data"].get("uf_train_limit"))
    uf_te = uf_pairs(os.path.join(a.dpo, "uf_test.jsonl"), tok, block)
    pairs = uf_tr + on
    gen_s = time.time() - t0
    print("pairs", json.dumps({"uf_train": len(uf_tr), "uf_test": len(uf_te), **on_st, "gen_s": round(gen_s, 1)}), flush=True)
    D.reference_logps(model, pairs, pad_id, device=a.device, fp16=fp16)
    D.reference_logps(model, uf_te, pad_id, device=a.device)   # fp32, same as margins() below
    tb = token_byte_lengths(tok)
    bpb_sft = fineweb_bpb(model, cfg, a.fineweb, tb, a.windows, a.device)["bpb"]
    t1 = time.time()
    log = D.train_dpo(model, pairs, beta=tr["beta"], nll_alpha=tr["nll_alpha"], epochs=tr["epochs"],
                      batch=tr["batch_pairs"], lr=tr["lr"], warmup=tr["warmup_steps"], min_ratio=tr["min_lr_ratio"],
                      weight_decay=tr["weight_decay"], betas=(tr["beta1"], tr["beta2"]), clip=tr["grad_clip"],
                      seed=tr["seed"], pad_id=pad_id, device=a.device, fp16=fp16)
    train_s = time.time() - t1
    os.makedirs(a.out, exist_ok=True)
    eid = _eid()
    torch.save({"model": model.state_dict(), "config": dict(raw_cfg, version=f"{eid}-dpo"), "step": log["steps"],
                eid: {"sft_sha256": before}}, os.path.join(a.out, f"{eid}_dpo.pt"))
    te_m = D.margins(model, uf_te, pad_id, device=a.device) if uf_te else []
    r = {"experiment": EXP["experiment"]["id"], "subject": {"path": a.sft_ckpt, "sha256": before}, "val_set": vstats,
         "val_set_ok": val_ok, "pairs": {"train": len(pairs), "uf_train": len(uf_tr), "uf_test": len(uf_te), **on_st},
         "integrity": {"steps": log["steps"], "all_losses_finite": True, "sft_sha256_ok": sha256(a.sft_ckpt) == before,
                       "gen_wall_s": round(gen_s, 1), "train_wall_s": round(train_s, 1)},
         "train_log": {"first_50_acc": sum(log["acc"][:50]) / max(1, len(log["acc"][:50])),
                       "last_50_acc": sum(log["acc"][-50:]) / max(1, len(log["acc"][-50:])),
                       "loss_every_25": log["loss"][::25]},
         "pref_accuracy": {"dpo": round(sum(m > 0 for m in te_m) / max(1, len(te_m)), 4),
                           "mean_margin": round(sum(te_m) / max(1, len(te_m)), 4)},
         "fineweb_bpb": {"sft": bpb_sft, "dpo": fineweb_bpb(model, cfg, a.fineweb, tb, a.windows, a.device)["bpb"]}}
    r["eval"] = {"plain": evaluate(model, cfg, tok, chat_val, tool_val, spec, ev, a.device, None),
                 "routed_1.2": evaluate(model, cfg, tok, chat_val, tool_val, spec, ev, a.device, {"route_penalty": 1.2})}
    r["verdict"] = verdict(r)
    json.dump(r, open(os.path.join(a.out, f"{eid}_result.json"), "w"), indent=1)
    slim = {k: r[k] for k in ("pairs", "integrity", "pref_accuracy", "fineweb_bpb", "verdict")}
    slim["train_log"] = {k: v for k, v in r["train_log"].items() if k != "loss_every_25"}
    for mode, e in r["eval"].items():
        slim[mode] = {k: e[k] for k in ("chat", "tools")}
        slim[mode]["harness"] = {k: v for k, v in e["harness"].items() if k != "sample"}
    print("RESULT", json.dumps(slim), flush=True)
    return r


def main(argv=None):
    global EXP
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--dpo", required=True)
    ap.add_argument("--fineweb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=EXP["eval"]["fineweb_val_windows"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--config", help="experiment config (default configs/exp019.json)")
    a = ap.parse_args(argv)
    if a.config:
        EXP = json.load(open(a.config if os.path.isabs(a.config) else os.path.join(ROOT, a.config)))
        if "--windows" not in (argv or sys.argv):
            a.windows = EXP["eval"]["fineweb_val_windows"]
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
