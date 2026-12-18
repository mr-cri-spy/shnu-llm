"""Data-parallel training (2 CPU processes, gloo): identical weights on every rank, one writer,
clean time-budget stop and resume, unchanged global batch."""
import json
import os
import socket
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as tdist
import torch.multiprocessing as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.data import PackedDataset  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.training import train  # noqa: E402


def _port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _worker(rank, world, port, out, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    tdist.init_process_group("gloo", rank=rank, world_size=world)
    cfg = ShnuConfig(vocab_size=64, n_layers=1, n_heads=2, d_model=32, block_size=16, batch_size=2,
                     grad_accum_steps=2, max_steps=8, warmup_steps=2, eval_interval=4, eval_iters=2,
                     checkpoint_interval=4, log_interval=1, sample_interval=10 ** 9, out_dir=out, dtype="float32")
    ids = np.random.RandomState(0).randint(0, 64, 4000)
    ds = {"train": PackedDataset(ids[:3000], 16, "cpu"), "val": PackedDataset(ids[3000:], 16, "cpu")}
    torch.manual_seed(0)
    m = ShnuLM(cfg)
    r = train(m, ds, cfg, "cpu", verbose=False)
    flat = torch.cat([p.detach().flatten() for p in m.parameters()])
    gathered = [torch.zeros_like(flat) for _ in range(world)]
    tdist.all_gather(gathered, flat)
    q.put((rank, all(torch.equal(gathered[0], g) for g in gathered), r.get("steps"), "final_val_loss" in r))
    tdist.destroy_process_group()


def test_two_ranks_identical_weights_single_writer(tmp_path):
    q = mp.get_context("spawn").Queue()
    mp.spawn(_worker, args=(2, _port(), str(tmp_path), q), nprocs=2, join=True)
    res = sorted(q.get() for _ in range(2))
    assert all(same for _, same, _, _ in res)                 # DDP kept replicas in lockstep
    assert [steps for *_, steps, _ in [(a, b, c, d) for a, b, c, d in res]] == [8, 8]
    assert res[0][3] and not res[1][3]                        # only rank 0 evaluates at the end
    ck = torch.load(tmp_path / "checkpoints" / "checkpoint_latest.pt", weights_only=False)
    assert ck["step"] == 8 and not any(k.startswith("module.") for k in ck["model"])


def test_runner_torchrun_stop_and_resume(tmp_path):
    data = tmp_path / "data"
    w = {s: SH.ShardWriter(str(data), s, 400) for s in ("train", "val")}
    docs = [{"id": f"d{i}", "text": "x" * (20 + i % 30)} for i in range(400)]
    SH.tokenize_documents(docs, lambda ts: [[(len(t) + j) % 30 + 4 for j in range(len(t))] for t in ts], 3, w, 200)
    SH.write_manifest(str(data), {s: w[s].close() for s in w}, 3, {})
    out = tmp_path / "out"
    base = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            os.path.join(ROOT, "scripts", "run_exp010.py"), "--data", str(data), "--out", str(out),
            "--device", "cpu", "--smoke"]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    subprocess.run(base + ["--wall-hours", "0"], check=True, env=env, capture_output=True, timeout=300)
    s1 = json.load(open(next(out.glob("session_000000-*.json"))))
    assert s1["world_size"] == 2 and not s1["finished"] and s1["end_step"] == 1
    latest = str(out / "checkpoints" / "checkpoint_latest.pt")
    subprocess.run(base + ["--wall-hours", "5", "--resume", latest], check=True, env=env,
                   capture_output=True, timeout=300)
    s2 = json.load(open(next(out.glob("session_000001-*.json"))))
    assert s2["finished"] and s2["end_step"] == 6 and s2["all_logged_losses_finite"]
    assert len(list(out.glob("session_*.json"))) == 2          # one report per session, not per rank
