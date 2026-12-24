#!/usr/bin/env python3
"""EXP-017: reply-time repetition controls on SHNU GPT (docs/experiments/EXP-017.md). No training.

  python scripts/run_exp017.py --sft-ckpt exp016_sft.pt --tokenizer shnu_bpe.json --sft sft_exp016 \
      --out runs/exp017 [--device cuda]
  ... --smoke   # any checkpoint, no version / val-set checks, for tests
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
from shnu_llm.model import apply_repetition_controls  # noqa: E402
from shnu_llm.tokenizer import load_tokenizer  # noqa: E402
from run_exp016 import chat_repetition, load_jsonl, sha256, tool_test  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp017.json")))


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
    return cfg, m


@torch.no_grad()
def eos_banned_content(m, tok, cfg, prompts, n_new, dec):
    """EXP-010's EOS-banned greedy (run_exp004.gen_metrics) with decoding controls added."""
    m.eval()
    eos = tok.token_to_id("<eos>")
    rows = []
    for p in prompts:
        x = torch.tensor([tok.encode(p).ids])
        for _ in range(n_new):
            lg = m(x[:, -cfg.block_size:])[0][:, -1, :]
            lg[:, eos] = -float("inf")
            lg = apply_repetition_controls(lg.clone(), x, dec["repetition_penalty"], dec["no_repeat_ngram_size"])
            x = torch.cat([x, lg.argmax(-1, keepdim=True)], 1)
        text = tok.decode(x[0].tolist())
        r = S.repetition_metrics(tok.encode(text).ids)
        r.update(S.content_repetition_metrics(text))
        rows.append(r)
    return round(sum(r["content_word_rep"] for r in rows) / len(rows), 4)


def harness(m, tok, cfg, spec, dec):
    S.set_seed(spec.get("seed", 1337))
    gens = S.evaluate_generation(m, tok, cfg, "cpu", spec["prompts"], spec.get("max_new_tokens", 80),
                                 eos_id=tok.token_to_id("<eos>"), **dec)
    return {"rep": round(sum(g["repetition"]["repeated_ngram_frac"] for g in gens) / len(gens), 4),
            "content_word_rep": eos_banned_content(m, tok, cfg, spec["prompts"], spec.get("max_new_tokens", 80), dec),
            "sample": gens[0]["text"]}


def setting_passes(s: dict) -> bool:
    g = EXP["gates"]
    return (s["harness"]["rep"] <= g["repetition_max"] and s["chat"]["mean_repeated_ngram_frac"] <= g["repetition_max"]
            and s["harness"]["content_word_rep"] <= g["content_word_rep_max"]
            and s["tools"]["valid_call_rate"] >= g["valid_call_min"] and s["tools"]["false_call_rate"] <= g["false_call_max"])


def g0(r: dict) -> bool:
    g, s0 = EXP["gates"], r["settings"]["S0"]
    ref, tol = g["G0_reference"], g["G0_tolerance"]
    got = {"harness_rep": s0["harness"]["rep"], "harness_content_word_rep": s0["harness"]["content_word_rep"],
           "chat_rep": s0["chat"]["mean_repeated_ngram_frac"], "valid_call_rate": s0["tools"]["valid_call_rate"]}
    return r["val_set_ok"] and all(abs(got[k] - ref[k]) <= tol[k] for k in ref)


def run(a) -> dict:
    fr = EXP["frozen"]
    tok = load_tokenizer(a.tokenizer)
    before = sha256(a.sft_ckpt)
    cfg, model = load_sft(a.sft_ckpt, a.smoke)
    val = load_jsonl(os.path.join(a.sft, "val.jsonl"))
    stats_p = os.path.join(a.sft, "stats.json")
    vstats = json.load(open(stats_p))["val"] if os.path.exists(stats_p) else {}
    val_ok = a.smoke or (vstats.get("n") == 2283 and vstats.get("tokens") == 834357)
    chat_val = [c for c in val if c["source"] in ("oasst1", "dolly")][:fr["chat_cases"]]
    tool_val = [c for c in val if c["source"] == "glaive"]
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    r = {"experiment": "EXP-017", "subject": {"path": a.sft_ckpt, "sha256": before},
         "val_set": vstats, "val_set_ok": val_ok, "settings": {}}
    for st in EXP["settings"]:
        dec = {"repetition_penalty": st["repetition_penalty"], "no_repeat_ngram_size": st["no_repeat_ngram_size"]}
        t0 = time.time()
        model.to(a.device)
        chat, chat_s = chat_repetition(model, tok, chat_val, fr["max_new_tokens"], a.device, dec=dec)
        tools, tool_s = tool_test(model, tok, tool_val, fr["tool_call_cases"], fr["no_call_cases"],
                                  fr["tool_max_new_tokens"], a.device, dec=dec)
        model.to("cpu")
        h = harness(model, tok, cfg, spec, dec)
        s = {"decoding": dec, "harness": h, "chat": chat, "tools": tools,
             "samples": {"chat": chat_s[:3], "tools": tool_s[:2]}, "wall_s": round(time.time() - t0, 1)}
        s["passes"] = setting_passes(s)
        r["settings"][st["id"]] = s
        print(st["id"], json.dumps({k: s[k] for k in ("decoding", "chat", "tools", "passes", "wall_s")}),
              "harness", json.dumps({k: v for k, v in h.items() if k != "sample"}), flush=True)
    after = sha256(a.sft_ckpt)
    sel = next((sid for sid in ("S1", "S2", "S3", "S4", "S5") if r["settings"].get(sid, {}).get("passes")), None)
    r["verdict"] = {"G0": g0(r), "G_weights": before == after, "selected": sel}
    r["verdict"]["PASS"] = r["verdict"]["G0"] and r["verdict"]["G_weights"] and sel is not None
    os.makedirs(a.out, exist_ok=True)
    json.dump(r, open(os.path.join(a.out, "exp017_result.json"), "w"), indent=1)
    print("VERDICT", json.dumps(r["verdict"]), flush=True)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
