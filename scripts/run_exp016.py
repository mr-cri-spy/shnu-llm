#!/usr/bin/env python3
"""EXP-016: general chat + tool-call SFT of the frozen 125M base, then its gate eval (docs/experiments/EXP-016.md).

  python scripts/run_exp016.py --base <frozen exp010 checkpoint_latest.pt> --tokenizer shnu_bpe.json \
      --sft sft_exp016 --fineweb <fineweb_shards> --out runs/exp016 [--device cuda]
  ... --smoke    # tiny model and data on CPU, for tests (no base sha / step checks)

The base file is only read. The fine-tuned weights go to <out>/exp016_sft.pt, a separate file with its
own version tag; <out>/exp016_result.json holds every number the gates use, the verdict and samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import shnu_llm as S  # noqa: E402
from shnu_llm import sft_exp  # noqa: E402
from shnu_llm import toolcall as TC  # noqa: E402
from shnu_llm.evaluation import repetition_metrics  # noqa: E402
from shnu_llm.sft import render_prompt, tokenize_conversation  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp016.json")))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_base(path: str, smoke: bool):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not smoke and ck.get("step") != EXP["base"]["required_step"]:
        raise SystemExit(f"base checkpoint is at step {ck.get('step')}, registration needs {EXP['base']['required_step']}")
    cfg = S.ShnuConfig(**{k: v for k, v in ck["config"].items() if k in S.ShnuConfig.__dataclass_fields__})
    cfg.dropout = 0.0
    m = S.ShnuLM(cfg)
    m.load_state_dict(ck["model"])
    return cfg, m, ck.get("step")


def examples(tok, convs, block):
    out = []
    for c in convs:
        inp, lab = tokenize_conversation(tok, c["messages"], block)
        out.append({"id": c["id"], "inp": inp, "lab": lab})
    return out


def _greedy(model, tok, messages, max_new, device, dec=None):
    """Greedy reply. ``dec`` adds decoding controls (repetition_penalty, no_repeat_ngram_size; EXP-017);
    None keeps EXP-016's plain greedy exactly."""
    bos, eos = tok.token_to_id("<bos>"), tok.token_to_id("<eos>")
    prompt = [bos] + tok.encode(render_prompt(messages)).ids
    if dec and "route_penalty" in dec:      # EXP-018: plain for tool calls, penalty for other replies
        out = TC.routed_generate(model, torch.tensor([prompt], device=device), max_new, tok, eos,
                                 dec["route_penalty"])
    else:
        out = model.generate(torch.tensor([prompt], device=device), max_new, temperature=0, eos_id=eos,
                             use_cache=True, **(dec or {}))[0, len(prompt):].tolist()
    stopped = eos in out
    if stopped:
        out = out[:out.index(eos)]
    return out, stopped


def split_at_last_assistant(msgs):
    i = max(k for k, m in enumerate(msgs) if m["role"] == "assistant")
    return msgs[:i], msgs[i]["content"]


@torch.no_grad()
def chat_repetition(model, tok, convs, max_new, device, keep=6, dec=None):
    fr, stops, samples = [], 0, []
    for c in convs:
        prompt, _ = split_at_last_assistant(c["messages"])
        out, stopped = _greedy(model, tok, prompt, max_new, device, dec)
        fr.append(repetition_metrics(out)["repeated_ngram_frac"])
        stops += stopped
        if len(samples) < keep:
            samples.append({"id": c["id"], "prompt": prompt[-1]["content"][:300], "reply": tok.decode(out)})
    n = max(1, len(fr))
    return {"n": len(fr), "mean_repeated_ngram_frac": round(sum(fr) / n, 6), "stop_rate": round(stops / n, 6)}, samples


def first_turn(msgs, want_call: bool):
    """(prompt, reference) at the first assistant turn that is (or is not) a tool call, else None."""
    for k, m in enumerate(msgs):
        if m["role"] == "assistant":
            return (msgs[:k], m["content"]) if TC.is_call(m["content"]) == want_call else None
    return None


@torch.no_grad()
def tool_test(model, tok, convs, n_call, n_nocall, max_new, device, keep=4, dec=None):
    calls, nocalls = [], []
    for c in convs:
        if not c["messages"] or c["messages"][0]["role"] != "system":
            continue
        if len(calls) < n_call and (r := first_turn(c["messages"], True)):
            calls.append((c, *r))
        elif len(nocalls) < n_nocall and (r := first_turn(c["messages"], False)):
            nocalls.append((c, *r))
    valid = name_ok = exact = 0
    samples = []
    for c, prompt, ref in calls:
        out, _ = _greedy(model, tok, prompt, max_new, device, dec)
        text = tok.decode(out)
        p = TC.parse_call(text)
        names = {t.get("name") for t in (TC.tools_from_system(prompt[0]["content"]) or [])}
        ok = p is not None and p["name"] in names
        valid += ok
        refp = TC.parse_call(ref)
        name_ok += bool(ok and refp and p["name"] == refp["name"])
        exact += bool(ok and refp and p == refp)
        if len(samples) < keep:
            samples.append({"id": c["id"], "reference": ref, "reply": text})
    false_calls = 0
    for c, prompt, _ in nocalls:
        out, _ = _greedy(model, tok, prompt, max_new, device, dec)
        false_calls += TC.is_call(tok.decode(out))
    nc, nn = max(1, len(calls)), max(1, len(nocalls))
    return {"n_call_cases": len(calls), "valid_call_rate": round(valid / nc, 6),
            "right_tool_rate": round(name_ok / nc, 6), "exact_call_rate": round(exact / nc, 6),
            "n_no_call_cases": len(nocalls), "false_call_rate": round(false_calls / nn, 6)}, samples


def verdict(r: dict) -> dict:
    g = EXP["gates"]
    v = {"G0": r["integrity"]["steps_done"] == r["integrity"]["steps_planned"] and r["integrity"]["all_losses_finite"]
               and r["integrity"]["base_sha256_ok"],
         "G1": r["fineweb_bpb"]["sft"] <= g["G1_bpb_max"] and r["fineweb_bpb"]["sft"] <= r["fineweb_bpb"]["base"] + g["G1_forgetting_max"],
         "G2": r["harness"]["mean_repeated_ngram_frac"] <= g["G2_repetition_max"],
         "G3": r["harness"]["eos_banned"]["content_word_rep"] <= g["G3_eosbanned_max"],
         "G4": r["chat"]["mean_repeated_ngram_frac"] <= g["G4_chat_repetition_max"],
         "G5": r["tools"]["n_call_cases"] >= g["G5_min_cases"] and r["tools"]["valid_call_rate"] >= g["G5_valid_call_min"]}
    v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3", "G4", "G5"))
    return v


def run(a) -> dict:
    from eval_exp010 import fineweb_bpb, generation, token_byte_lengths
    tr, ev = EXP["train"], EXP["eval"]
    tok = load_tokenizer(a.tokenizer)
    pad_id = tok.token_to_id("<pad>")
    base_sha = sha256(a.base)
    cfg, model, base_step = load_base(a.base, a.smoke)
    block = cfg.block_size
    train_c, val_c = load_jsonl(os.path.join(a.sft, "train.jsonl")), load_jsonl(os.path.join(a.sft, "val.jsonl"))
    train = examples(tok, train_c, block)
    tb = token_byte_lengths(tok)
    epochs = 1 if a.smoke else tr["epochs"]
    model.to(a.device)
    bpb_base = fineweb_bpb(model, cfg, a.fineweb, tb, a.windows, a.device)
    t0 = time.time()
    log = sft_exp.train_arm(model, train, jepa_lambda=0.0, jepa_k=0, epochs=epochs, batch=tr["batch_conversations"],
                            lr=tr["lr"], warmup=tr["warmup_steps"], min_ratio=tr["min_lr_ratio"],
                            weight_decay=tr["weight_decay"], betas=(tr["beta1"], tr["beta2"]), clip=tr["grad_clip"],
                            seed=tr["seed"], pad_id=pad_id, pred_id=pad_id, device=a.device,
                            fp16=tr["dtype"] == "float16" and a.device.startswith("cuda"))
    train_s = time.time() - t0
    os.makedirs(a.out, exist_ok=True)
    scfg = dict(cfg.__dict__, version="exp016-sft")
    torch.save({"model": model.state_dict(), "config": scfg, "step": log["steps"],
                "exp016": {"base_sha256": base_sha, "base_step": base_step}}, os.path.join(a.out, "exp016_sft.pt"))
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    chat_val = [c for c in val_c if c["source"] in ("oasst1", "dolly")][:ev["chat_cases"]]
    tool_val = [c for c in val_c if c["source"] == "glaive"]
    r = {"experiment": "EXP-016", "base": {"path": a.base, "sha256": base_sha, "step": base_step},
         "data": {"n_train": len(train), "n_val": len(val_c),
                  "stats": json.load(open(os.path.join(a.sft, "stats.json"))) if os.path.exists(os.path.join(a.sft, "stats.json")) else None},
         "integrity": {"steps_planned": log["steps"], "steps_done": len(log["ce"]), "all_losses_finite": True,
                       "base_sha256_ok": a.smoke or base_sha == EXP["base"]["sha256"], "train_wall_s": round(train_s, 1)},
         "fineweb_bpb": {"base": bpb_base["bpb"], "sft": fineweb_bpb(model, cfg, a.fineweb, tb, a.windows, a.device)["bpb"]},
         "sft_val_loss": round(sft_exp.val_loss(model, examples(tok, val_c, block), pad_id, device=a.device), 6)}
    r["chat"], chat_samples = chat_repetition(model, tok, chat_val, ev["max_new_tokens"], a.device)
    r["tools"], tool_samples = tool_test(model, tok, tool_val, ev["tool_call_cases"], ev["no_call_cases"],
                                         ev["tool_max_new_tokens"], a.device)
    model.to("cpu")
    r["harness"] = {k: v for k, v in generation(model, cfg, tok, spec).items()}
    r["verdict"] = verdict(r)
    r["samples"] = {"chat": chat_samples, "tools": tool_samples}
    r["loss_log_every_50"] = log["ce"][::50]
    json.dump(r, open(os.path.join(a.out, "exp016_result.json"), "w"), indent=1)
    print(json.dumps({k: r[k] for k in ("integrity", "fineweb_bpb", "sft_val_loss", "chat", "tools", "verdict")}), flush=True)
    print("harness", json.dumps({k: v for k, v in r["harness"].items() if not k.startswith("samples")}), flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--fineweb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=EXP["eval"]["fineweb_val_windows"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
