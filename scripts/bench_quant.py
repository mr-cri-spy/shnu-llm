#!/usr/bin/env python3
"""fp32 vs int8-dynamic: serialized size, logit error and CPU tokens/s (KV-cache decode).
Random-init model of the given config: throughput/size only, NOT a quality statement."""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.quantize import quantize_int8_dynamic, serialized_size_mb


def tps(m, prompt, new, reps):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); m.generate(prompt.clone(), new, temperature=0.0, use_cache=True)
        best = min(best, time.perf_counter() - t)
    return new / best


ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/v0.2.json"); ap.add_argument("--new", type=int, default=128)
ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
cfg = S.ShnuConfig(**json.load(open(a.config))); S.set_seed(1337)
m = S.ShnuLM(cfg).eval(); q = quantize_int8_dynamic(m)
x = torch.randint(0, cfg.vocab_size, (4, 64))
with torch.no_grad():
    la, _ = m(x); lb, _ = q(x)
p = torch.randint(0, cfg.vocab_size, (1, 16))
tps(m, p, 4, 1); tps(q, p, 4, 1)
print(json.dumps({"random_init": True, "params": m.num_params(), "threads": torch.get_num_threads(),
    "size_mb_fp32": round(serialized_size_mb(m), 1), "size_mb_int8": round(serialized_size_mb(q), 1),
    "rel_max_abs_logit_err": round(((la - lb).abs().max() / la.abs().max()).item(), 4),
    "top1_agreement": round((la.argmax(-1) == lb.argmax(-1)).float().mean().item(), 4),
    "tokens_per_s_fp32_kvcache": round(tps(m, p, a.new, a.reps), 1),
    "tokens_per_s_int8_kvcache": round(tps(q, p, a.new, a.reps), 1)}, indent=2))
