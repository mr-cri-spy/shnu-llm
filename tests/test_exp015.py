"""EXP-015: distillation loss, registration consistency, both arms on tiny shards, eval wiring, kernel build."""
import importlib.util
import json
import math
import os
import sys
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.distill import distill_loss  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402

EXP = json.load(open(os.path.join(ROOT, "configs", "exp015.json")))


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_registration_consistent():
    t, m = EXP["train"], EXP["model"]
    assert EXP["experiment"]["status"] == "REGISTERED, NOT RUN"
    assert t["tokens_per_step"] == t["batch_size"] * t["grad_accum_steps"] * m["block_size"]
    assert t["tokens_total"] == t["max_steps"] * t["tokens_per_step"]
    arch = json.load(open(os.path.join(ROOT, m["arch_config"])))
    assert all(arch[k] == m[k] for k in ("vocab_size", "n_layers", "n_heads", "d_model", "block_size"))
    e10 = json.load(open(os.path.join(ROOT, "configs", "exp010.json")))
    assert m["tokenizer_sha256"] == e10["model"]["tokenizer_sha256"]
    assert EXP["data"]["dataset_revision"] == e10["data"]["dataset_revision"]
    assert EXP["teacher"]["required_step"] == e10["train"]["max_steps"]
    a, b = EXP["arms"]["A"], EXP["arms"]["B"]
    assert (a["distill_alpha"], a["teacher"]) == (0.0, False) and (b["distill_alpha"], b["teacher"]) == (0.5, True)
    assert a["distill_temperature"] == b["distill_temperature"] == 1.0


def test_distill_loss_math():
    torch.manual_seed(0)
    s, t = torch.randn(2, 5, 11), torch.randn(2, 5, 11)
    y = torch.randint(0, 11, (2, 5))
    ce = F.cross_entropy(s.view(-1, 11), y.view(-1))
    assert torch.allclose(distill_loss(s, t, y, 0.0), ce)
    lp_s, lp_t = F.log_softmax(s.view(-1, 11), -1), F.log_softmax(t.view(-1, 11), -1)
    kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1).mean()
    assert torch.allclose(distill_loss(s, t, y, 1.0), kl, atol=1e-6)
    assert torch.allclose(distill_loss(s, t, y, 0.5), 0.5 * ce + 0.5 * kl, atol=1e-6)
    assert torch.allclose(distill_loss(s, s.clone(), y, 1.0), torch.tensor(0.0), atol=1e-6)
    s16 = s.half().requires_grad_()
    distill_loss(s16, t.half(), y, 0.5).backward()
    assert torch.isfinite(s16.grad).all() and s16.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        distill_loss(s, t[..., :10], y, 0.5)


def _shards(tmp_path):
    data = tmp_path / "data"
    w = {s: SH.ShardWriter(str(data), s, 400) for s in ("train", "val")}
    docs = [{"id": f"d{i}", "text": "x" * (20 + i % 30)} for i in range(400)]
    SH.tokenize_documents(docs, lambda ts: [[(len(t) + j) % 30 + 4 for j in range(len(t))] for t in ts], 3, w, 200)
    SH.write_manifest(str(data), {s: w[s].close() for s in w}, 3, {})
    return data


def _teacher(tmp_path):
    cfg = ShnuConfig(vocab_size=EXP["model"]["vocab_size"], n_layers=1, n_heads=2, d_model=48, block_size=16)
    torch.manual_seed(7)
    p = str(tmp_path / "teacher.pt")
    torch.save({"model": ShnuLM(cfg).state_dict(), "config": asdict(cfg), "step": 0}, p)
    return p


def test_both_arms_smoke(tmp_path):
    R = load("run_exp015", "scripts/run_exp015.py")
    data, teacher = _shards(tmp_path), _teacher(tmp_path)
    with pytest.raises(SystemExit, match="needs --teacher"):
        R.main(["--arm", "B", "--data", str(data), "--out", str(tmp_path / "x"), "--wall-hours", "1", "--smoke",
                "--device", "cpu"])
    with pytest.raises(SystemExit, match="takes no teacher"):
        R.main(["--arm", "A", "--teacher", teacher, "--data", str(data), "--out", str(tmp_path / "x"),
                "--wall-hours", "1", "--smoke", "--device", "cpu"])
    rep = {}
    for arm in ("A", "B"):
        out = tmp_path / arm
        args = ["--arm", arm, "--data", str(data), "--out", str(out), "--wall-hours", "5", "--device", "cpu", "--smoke"]
        if arm == "B":
            args += ["--teacher", teacher]
        assert R.main(args) == 0
        rep[arm] = json.load(open(next(out.glob("session_000000-*.json"))))
        assert rep[arm]["finished"] and rep[arm]["end_step"] == 6 and rep[arm]["all_logged_losses_finite"]
    assert rep["A"]["teacher"] is None and len(rep["B"]["teacher"]["sha256"]) == 64
    a = torch.load(tmp_path / "A" / "checkpoints" / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    b = torch.load(tmp_path / "B" / "checkpoints" / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
    # same seeded start, different loss: identical step-0 provenance, different final weights
    assert a["provenance"]["start_state_sha256"] == b["provenance"]["start_state_sha256"]
    assert any(not torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["config"]["version"] == "exp015-A" and b["config"]["version"] == "exp015-B"
    with pytest.raises(SystemExit, match="other arm"):
        R.main(["--arm", "A", "--data", str(data), "--out", str(tmp_path / "A2"), "--wall-hours", "1",
                "--device", "cpu", "--smoke", "--resume", str(tmp_path / "B" / "checkpoints" / "checkpoint_latest.pt")])


def test_eval_wiring(tmp_path):
    from shnu_llm.tokenizer import train_tokenizer, load_tokenizer
    from shnu_llm.training import save_checkpoint
    E = load("e015", "scripts/eval_exp015.py")
    texts = [f"Rivers carry sediment {i} toward the sea, shaping deltas and coasts." for i in range(300)]
    p = str(tmp_path / "t.json")
    train_tokenizer(iter(texts), 300, p)
    tok = load_tokenizer(p)
    data = tmp_path / "d"
    w = {s: SH.ShardWriter(str(data), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": t} for i, t in enumerate(texts)],
                          lambda ts: [e.ids for e in tok.encode_batch(ts)], tok.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(data), {s: w[s].close() for s in w}, tok.token_to_id("<eos>"), {})
    wt = tmp_path / "wt.txt"
    wt.write_text(" ".join(texts[:120]))
    paths = {}
    for arm in ("A", "B"):
        cfg = ShnuConfig(vocab_size=tok.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=16,
                         out_dir=str(tmp_path), version=f"exp015-{arm}")
        torch.manual_seed(len(arm))
        m = ShnuLM(cfg)
        log = {"train_loss": [3.0], "val_loss": [3.1], "loss_scale": [65536.0]}
        paths[arm] = str(tmp_path / f"{arm}.pt")
        save_checkpoint(paths[arm], m, torch.optim.AdamW(m.parameters()), cfg, EXP["train"]["max_steps"], 3.1, log)
    out = str(tmp_path / "o.json")
    assert E.main(["--arm-a", paths["A"], "--arm-b", paths["B"], "--teacher", paths["A"], "--data", str(data),
                   "--tokenizer", p, "--wikitext-file", str(wt), "--out", out, "--windows", "5",
                   "--wt-windows", "4", "--device", "cpu", "--skip-generation"]) == 0
    r = json.load(open(out))
    for k in ("A", "B", "teacher"):
        assert r[k]["fineweb_val"]["windows"] == 5 and r[k]["wikitext_val"]["windows"] == 4
    wv = r["A"]["wikitext_val"]
    assert math.isclose(wv["bpb"], wv["mean_ce_nats"] * wv["tokens"] / wv["bytes"] / math.log(2), rel_tol=1e-4)
    assert r["A"]["fineweb_val"] == r["teacher"]["fineweb_val"]
    v = r["verdict"]
    assert v["G0"] is True and v["G1"] == (r["B"]["fineweb_val"]["bpb"] <= r["A"]["fineweb_val"]["bpb"] - 0.01)
    assert v["G2"] == (r["B"]["wikitext_val"]["bpb"] <= r["A"]["wikitext_val"]["bpb"]) and "PASS" not in v
    assert len(r["wikitext"]["sha256"]) == 64


def test_kernel_build(tmp_path):
    mkd = load("mkd", "scripts/kaggle/make_kernel_dir.py")
    mkd.build(os.path.join(ROOT, "scripts/kaggle/exp015_kernel.py"), "c" * 40, "someone", "shnu-exp015",
              str(tmp_path / "k"), values={"WALL_HOURS": "11.0"})
    src = open(tmp_path / "k" / "kernel.py").read()
    assert 'WALL_HOURS = "11.0"' in src and "@@" not in src
    # order of the commands themselves (the module docstring also names the scripts)
    assert (src.index('"-m", "pytest"') < src.index('{REPO}/scripts/run_exp015.py')
            < src.index('{REPO}/scripts/eval_exp015.py'))
