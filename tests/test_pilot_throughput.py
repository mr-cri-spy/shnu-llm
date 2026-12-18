"""Roadmap 3.2 pilot tooling (CPU only): configs, sweep logic, decision rule, kernel + kernel-dir builder."""
import importlib.util
import json
import math
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402
from shnu_llm.checkpoint_safety import expected_param_count  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


P = _load("pilot_throughput", "scripts/pilot_throughput.py")
K = _load("make_kernel_dir", "scripts/kaggle/make_kernel_dir.py")
OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


def _params(rel):
    return expected_param_count(S.ShnuConfig(**json.load(open(os.path.join(ROOT, rel)))))


def test_scale_configs_hit_their_sizes():
    assert _params("configs/v0.2.json") == 33_890_816
    assert 65e6 <= _params("configs/scale_70m.json") <= 75e6
    assert abs(_params("configs/scale_125m.json") - 125e6) / 125e6 < 0.03
    for rel in ("configs/scale_70m.json", "configs/scale_125m.json"):
        c = S.ShnuConfig(**json.load(open(os.path.join(ROOT, rel))))
        assert c.d_model // c.n_heads == 64 and c.block_size == 512 and c.vocab_size == 16000


def test_sweep_skips_oom_keeps_64_seqs_and_picks_fastest(tmp_path):
    calls = []

    def bench(cfg, device, steps, warmup, verbose):
        calls.append((cfg.batch_size, cfg.grad_accum_steps, cfg.dtype))
        if cfg.batch_size == 16:
            raise OOM("CUDA out of memory. Tried to allocate")
        tps = {"float16": 1000.0, "bfloat16": 1200.0, "float32": 800.0}[cfg.dtype]
        return {"tokens_per_second": tps, "peak_vram_gb": 9.0, "nan_or_inf_detected": False}

    r = P.measure_config("configs/scale_125m.json", "cuda", 15, 3, bench=bench)
    assert calls == [(16, 4, "float16"), (8, 8, "float16"), (8, 8, "bfloat16"), (8, 8, "float32")]
    assert all(b * a == 64 for b, a, _ in calls)
    assert [x["oom"] for x in r["runs"]] == [True, False, False, False]
    assert r["best"] == {"micro_batch": 8, "dtype": "bfloat16", "tokens_per_second": 1200.0, "peak_vram_gb": 9.0}


def test_nan_runs_never_best_and_other_errors_propagate():
    def bench_nan(cfg, *a, **k):
        return {"tokens_per_second": 5000.0 if cfg.dtype == "bfloat16" else 900.0, "peak_vram_gb": 1.0,
                "nan_or_inf_detected": cfg.dtype == "bfloat16"}
    r = P.measure_config("configs/v0.2.json", "cuda", 15, 3, bench=bench_nan)
    assert r["best"]["dtype"] == "float16"

    def bench_bug(cfg, *a, **k):
        raise ValueError("a real bug, not OOM")
    with pytest.raises(ValueError):
        P.measure_config("configs/v0.2.json", "cuda", 15, 3, bench=bench_bug)


def test_all_oom_means_does_not_fit():
    def bench(cfg, *a, **k):
        raise OOM("CUDA out of memory")
    r = P.measure_config("configs/scale_125m.json", "cuda", 15, 3, bench=bench)
    assert r["best"] is None and len(r["runs"]) == 3


def test_projection_math():
    pr = P.projections(125_000_000, 2500.0)
    p20 = next(p for p in pr if p["tokens_per_param"] == 20)
    assert p20["tokens"] == 2_500_000_000
    assert math.isclose(p20["t4_hours_lower_bound"], round(2.5e9 / 2500 / 3600, 1))
    assert math.isclose(p20["weeks_of_free_quota"], round(2.5e9 / 2500 / 3600 / 30, 2))


def _row(cfg, params, tps):
    return {"config": cfg, "params": params, "projections": P.projections(params, tps)}


def test_decision_rule_r1_r2_r3():
    # 70M at 6000 tok/s: 20 tok/param = 1.4e9/6000/3600 = 64.8 h <= 75 -> R1 picks 70M (125M too slow)
    rows = [_row("configs/scale_70m.json", 70_000_000, 6000.0), _row("configs/scale_125m.json", 125_000_000, 3000.0)]
    assert P.recommend(rows) == {"rule": "R1", "config": "configs/scale_70m.json", "tokens_per_param": 20,
                                 "budget_t4_hours": 75.0}
    # nothing fits at 20; 125M at 10 tok/param = 1.25e9/5000/3600 = 69.4 h -> R2 picks 125M
    rows = [_row("configs/scale_70m.json", 70_000_000, 5000.0), _row("configs/scale_125m.json", 125_000_000, 5000.0)]
    rec = P.recommend(rows)
    assert (rec["rule"], rec["config"], rec["tokens_per_param"]) == ("R2", "configs/scale_125m.json", 10)
    # too slow for both -> R3; a config that did not fit (no projections) is ignored
    rows = [_row("configs/scale_70m.json", 70_000_000, 1000.0), {"config": "configs/scale_125m.json", "params": 1}]
    assert P.recommend(rows)["rule"] == "R3"


def test_cli_guards():
    with pytest.raises(SystemExit):
        P.main(["--device", "cpu", "--out", "x.json"])                      # CPU needs --smoke
    if not torch.cuda.is_available():
        with pytest.raises(SystemExit):
            P.main(["--device", "cuda", "--out", "x.json"])                 # never fakes a GPU pilot


def test_cpu_smoke_end_to_end(tmp_path):
    cfg = tmp_path / "tiny.json"
    json.dump({"vocab_size": 256, "n_layers": 2, "n_heads": 2, "d_model": 32, "block_size": 16,
               "batch_size": 16, "grad_accum_steps": 4, "seed": 1, "dtype": "float32"}, open(cfg, "w"))
    out = tmp_path / "pilot.json"
    assert P.main(["--device", "cpu", "--smoke", "--configs", str(cfg), "--steps", "5", "--warmup", "1",
                   "--out", str(out)]) == 0
    d = json.load(open(out))
    assert d["smoke"] is True and "recommendation" not in d
    assert d["results"][0]["best"]["tokens_per_second"] > 0


def test_pilot_kernel_template():
    p = os.path.join(ROOT, "scripts/kaggle/pilot32_kernel.py")
    src = open(p).read()
    compile(src, p, "exec")
    assert src.count('"@@COMMIT@@"') == 1
    assert "/kaggle/input" not in src                       # synthetic data: no inputs needed
    assert "pilot_throughput.py" in src and "--device\", \"cuda\"" in src


def test_make_kernel_dir_private_gpu_t4(tmp_path):
    sha = "a" * 40
    meta = K.build(os.path.join(ROOT, "scripts/kaggle/pilot32_kernel.py"), sha, "someone", "shnu-pilot32",
                   str(tmp_path / "k"), datasets=["someone/shnu-llm-v02"])
    assert meta["is_private"] == "true" and meta["enable_gpu"] == "true"
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["kernel_type"] == "script"
    assert meta["title"].replace(" ", "-") == "shnu-pilot32" and meta["id"] == "someone/shnu-pilot32"
    on_disk = json.load(open(tmp_path / "k" / "kernel-metadata.json"))
    assert on_disk == meta
    body = open(tmp_path / "k" / "kernel.py").read()
    assert f'COMMIT = "{sha}"' in body and "@@COMMIT@@" not in body


@pytest.mark.parametrize("kw,err", [
    ({"commit": "abc123"}, "40-hex"),
    ({"slug": "Bad Slug"}, "slug"),
    ({"datasets": ["no-slash"]}, "invalid source"),
])
def test_make_kernel_dir_refusals(tmp_path, kw, err):
    args = {"kernel_path": os.path.join(ROOT, "scripts/kaggle/pilot32_kernel.py"), "commit": "b" * 40,
            "owner": "someone", "slug": "shnu-pilot32", "out_dir": str(tmp_path / "k")}
    args.update({k: v for k, v in kw.items() if k != "datasets"})
    with pytest.raises(ValueError, match=err):
        K.build(**args, datasets=kw.get("datasets", ()))


def test_make_kernel_dir_refuses_nonempty_dir_and_missing_placeholder(tmp_path):
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "x").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        K.build(os.path.join(ROOT, "scripts/kaggle/pilot32_kernel.py"), "c" * 40, "someone", "shnu-pilot32",
                str(tmp_path / "k"))
    bad = tmp_path / "bad.py"
    bad.write_text("print('no placeholder')\n")
    with pytest.raises(ValueError, match="placeholder"):
        K.build(str(bad), "c" * 40, "someone", "shnu-pilot32", str(tmp_path / "k2"))


def test_make_kernel_dir_cpu_only(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mkd", os.path.join(ROOT, "scripts", "kaggle", "make_kernel_dir.py"))
    mkd = importlib.util.module_from_spec(spec); spec.loader.exec_module(mkd)
    meta = mkd.build(os.path.join(ROOT, "scripts", "kaggle", "fineweb_prep_kernel.py"), "a" * 40, "someone",
                     "shnu-fineweb-prep", str(tmp_path / "k"), datasets=["someone/shnu-llm-v02"], cpu_only=True)
    assert meta["enable_gpu"] == "false" and "machine_shape" not in meta and meta["is_private"] == "true"
    assert '"' + "a" * 40 + '"' in open(tmp_path / "k" / "kernel.py").read()
