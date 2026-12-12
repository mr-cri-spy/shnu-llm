#!/usr/bin/env python3
"""CPU tokens/s of ShnuLM.generate with and without the KV-cache.

Uses a RANDOM-INIT model of the given config (throughput only; says nothing about
quality). Greedy decode, so both paths produce identical tokens (asserted).
Usage: python scripts/bench_generate.py --config configs/v0.2.json --new 128
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S


def run(model, prompt, new, use_cache, reps):
    best = None
    for _ in range(reps):
        t = time.perf_counter()
        out = model.generate(prompt.clone(), new, temperature=0.0, use_cache=use_cache)
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return out, new / best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v0.2.json")
    ap.add_argument("--prompt-len", type=int, default=16)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = S.ShnuConfig(**json.load(open(a.config)))
    S.set_seed(1337)
    m = S.ShnuLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, a.prompt_len))
    run(m, prompt, 4, True, 1); run(m, prompt, 4, False, 1)          # warm-up
    o0, tps0 = run(m, prompt, a.new, False, a.reps)
    o1, tps1 = run(m, prompt, a.new, True, a.reps)
    assert torch.equal(o0, o1), "cache/no-cache outputs differ"
    print(json.dumps({"params": m.num_params(), "threads": torch.get_num_threads(),
                      "prompt_len": a.prompt_len, "new_tokens": a.new, "random_init": True,
                      "tokens_per_s_no_cache": round(tps0, 2),
                      "tokens_per_s_kv_cache": round(tps1, 2),
                      "speedup": round(tps1 / tps0, 2), "outputs_identical": True}, indent=2))


if __name__ == "__main__":
    main()
