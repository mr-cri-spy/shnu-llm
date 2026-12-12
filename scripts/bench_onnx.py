#!/usr/bin/env python3
"""ONNX Runtime vs PyTorch, both WITHOUT KV-cache (the ONNX graph is full-sequence),
greedy decode tokens/s + file size + logit error. Random-init model: no quality claim."""
import argparse, json, os, sys, tempfile, time
import numpy as np, torch
import onnxruntime as ort
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import shnu_llm as S
from shnu_llm.onnx_export import export_onnx

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/v0.2.json"); ap.add_argument("--new", type=int, default=64)
a = ap.parse_args()
cfg = S.ShnuConfig(**json.load(open(a.config))); S.set_seed(1337)
m = S.ShnuLM(cfg).eval()
with tempfile.TemporaryDirectory() as d:
    path = export_onnx(m, os.path.join(d, "m.onnx"), seq_len=16)
    size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 1e6
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    p = torch.randint(0, cfg.vocab_size, (1, 16))
    x = torch.randint(0, cfg.vocab_size, (2, 64))
    err = (torch.from_numpy(sess.run(None, {"idx": x.numpy()})[0]) - m(x)[0]).abs().max().item()

    def ort_gen(n):
        ids = p.numpy()
        for _ in range(n):
            lg = sess.run(None, {"idx": ids[:, -cfg.block_size:]})[0][:, -1]
            ids = np.concatenate([ids, lg.argmax(-1)[:, None]], 1)
        return ids
    ort_gen(2); m.generate(p.clone(), 2, temperature=0.0)
    t = time.perf_counter(); o = ort_gen(a.new); t_ort = time.perf_counter() - t
    t = time.perf_counter(); r = m.generate(p.clone(), a.new, temperature=0.0); t_pt = time.perf_counter() - t
    print(json.dumps({"random_init": True, "threads": torch.get_num_threads(),
        "onnx_total_mb_incl_external_data": round(size, 1), "max_abs_logit_err": err,
        "greedy_tokens_identical": bool(np.array_equal(o, r.numpy())),
        "tokens_per_s_onnxruntime_no_cache": round(a.new / t_ort, 1),
        "tokens_per_s_pytorch_no_cache": round(a.new / t_pt, 1)}, indent=2))
