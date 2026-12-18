#!/usr/bin/env python3
"""EXP-010 gate evaluation (docs/experiments/EXP-010.md, section 5). CPU or GPU.

  python scripts/eval_exp010.py --ckpt exp010/checkpoints/checkpoint_latest.pt \
      --baseline exp006_candidate.pt --data fineweb_shards --tokenizer shnu_bpe.json --out exp010_eval.json

FineWeb-Edu val BPB is exact: the first --windows non-overlapping (block+1)-token windows of the val
shards, summed CE in nats over every target token, divided by the UTF-8 byte length of those
targets (byte-level BPE: a token's byte length is the length of its token string; special tokens
count 0 bytes). Generation metrics mirror scripts/run_exp006.py (seed and prompts from
evaluation/eval_prompts.json).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import shnu_llm as S  # noqa: E402
from shnu_llm.shards import MANIFEST  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))


def token_byte_lengths(tok) -> np.ndarray:
    """UTF-8 bytes each token id stands for (byte-level BPE); special tokens -> 0."""
    specials = {tok.token_to_id(t) for t in S.SPECIAL_TOKENS if tok.token_to_id(t) is not None}
    n = tok.get_vocab_size()
    out = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if i not in specials:
            out[i] = len(tok.id_to_token(i))
    return out


def load_any(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "model" in ck and "config" in ck:
        c = ck["config"]
        cfg = S.ShnuConfig(**{k: v for k, v in c.items() if k in S.ShnuConfig.__dataclass_fields__})
        sd = ck["model"]
    else:                                     # bare state dict (v0.2.x candidates)
        cfg = S.ShnuConfig(**json.load(open(os.path.join(ROOT, "configs/v0.2.json"))))
        cfg.vocab_size = 16000
        sd, ck = ck, {}
    m = S.ShnuLM(cfg)
    m.load_state_dict(sd)
    m.eval()
    return cfg, m, ck


@torch.no_grad()
def fineweb_bpb(m, cfg, data_dir: str, tok_bytes: np.ndarray, windows: int, device: str) -> dict:
    man = json.load(open(os.path.join(data_dir, MANIFEST)))
    T = cfg.block_size
    nats = 0.0
    nbytes = ntok = done = 0
    for e in man["shards"]["val"]:
        a = np.memmap(os.path.join(data_dir, e["file"]), dtype=np.uint16, mode="r")
        for k in range(len(a) // (T + 1)):
            if done >= windows:
                break
            w = torch.from_numpy(a[k * (T + 1):(k + 1) * (T + 1)].astype(np.int64)).unsqueeze(0).to(device)
            logits = m(w[:, :-1])[0].float()
            nats += F.cross_entropy(logits.view(-1, logits.size(-1)), w[:, 1:].reshape(-1), reduction="sum").item()
            tgt = w[0, 1:].cpu().numpy()
            nbytes += int(tok_bytes[tgt].sum())
            ntok += tgt.size
            done += 1
        if done >= windows:
            break
    if done < windows:
        raise SystemExit(f"val shards hold only {done} windows of {T + 1} tokens; asked for {windows}")
    return {"windows": done, "tokens": ntok, "bytes": nbytes, "mean_ce_nats": round(nats / ntok, 6),
            "bpb": round(nats / math.log(2) / nbytes, 6)}


def generation(m, cfg, tok, spec) -> dict:
    from run_exp004 import gen_metrics
    S.set_seed(spec.get("seed", 1337))
    gens = S.evaluate_generation(m, tok, cfg, "cpu", spec["prompts"], spec.get("max_new_tokens", 80),
                                 eos_id=tok.token_to_id("<eos>"))
    rep = round(sum(g["repetition"]["repeated_ngram_frac"] for g in gens) / len(gens), 4)
    banned, rows = gen_metrics(m, tok, cfg, spec["prompts"], spec.get("max_new_tokens", 80), True)
    return {"mean_repeated_ngram_frac": rep, "eos_banned": banned,
            "samples_harness": [g["text"] for g in gens], "samples_eos_banned": [r["text"] for r in rows]}


def integrity(ck: dict) -> dict:
    log = ck.get("log", {})
    losses = [v for k in ("train_loss", "val_loss") for v in log.get(k, [])]
    scales = log.get("loss_scale", [])
    return {"step": ck.get("step"), "max_steps": EXP["train"]["max_steps"],
            "n_evals": len(log.get("val_loss", [])),
            "losses_finite": bool(losses) and all(math.isfinite(v) for v in losses),
            "loss_scales_ok": bool(scales) and all(math.isfinite(s) and s > 0 for s in scales)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-generation", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    spec = json.load(open(os.path.join(ROOT, "evaluation/eval_prompts.json")))
    tok = S.load_tokenizer(a.tokenizer)
    tb = token_byte_lengths(tok)
    out = {"experiment": "EXP-010", "windows": a.windows}
    for name, path in (("exp010", a.ckpt), ("v0.2.1", a.baseline)):
        cfg, m, ck = load_any(path)
        m.to(a.device)
        r = {"fineweb_val": fineweb_bpb(m, cfg, a.data, tb, a.windows, a.device)}
        m.to("cpu")
        if not a.skip_generation:
            r.update(generation(m, cfg, tok, spec))
        if name == "exp010":
            r["integrity"] = integrity(ck)
        out[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if not k.startswith("samples")}), flush=True)
    g, e, b = EXP["gates"], out["exp010"], out["v0.2.1"]
    it = e["integrity"]
    v = {"G0": it["step"] == it["max_steps"] and it["losses_finite"] and it["loss_scales_ok"],
         "G1": e["fineweb_val"]["bpb"] <= b["fineweb_val"]["bpb"] - g["G1_fineweb_bpb_margin"]}
    if not a.skip_generation:
        v["G2"] = e["mean_repeated_ngram_frac"] <= g["G2_repetition_max"]
        v["G3"] = e["eos_banned"]["content_word_rep"] <= g["G3_eosbanned_max"]
        v["PASS"] = all(v[k] for k in ("G0", "G1", "G2", "G3"))
    out["verdict"] = v
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(v), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
