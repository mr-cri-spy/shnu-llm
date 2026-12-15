"""scripts/eval_exp010.py: exact byte accounting, BPB on tiny shards, gate wiring."""
import importlib.util
import json
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from shnu_llm import shards as SH  # noqa: E402
from shnu_llm.config import ShnuConfig  # noqa: E402
from shnu_llm.model import ShnuLM  # noqa: E402
from shnu_llm.tokenizer import train_tokenizer, load_tokenizer  # noqa: E402
from shnu_llm.training import save_checkpoint  # noqa: E402

spec = importlib.util.spec_from_file_location("e010", os.path.join(ROOT, "scripts", "eval_exp010.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
TEXTS = [f"Rivers carry sediment {i} toward the sea, shaping deltas and coasts." for i in range(300)]


def test_byte_lengths_exact(tmp_path):
    p = str(tmp_path / "t.json")
    train_tokenizer(iter(TEXTS), 300, p)
    tok = load_tokenizer(p)
    tb = E.token_byte_lengths(tok)
    for t in TEXTS[:20] + ["naïve café — ünïcode ✓"]:
        assert int(tb[tok.encode(t).ids].sum()) == len(t.encode())


def test_bpb_and_gates(tmp_path):
    p = str(tmp_path / "t.json")
    train_tokenizer(iter(TEXTS), 300, p)
    tok = load_tokenizer(p)
    data = tmp_path / "d"
    w = {s: SH.ShardWriter(str(data), s, 5000) for s in ("train", "val")}
    SH.tokenize_documents([{"id": str(i), "text": t} for i, t in enumerate(TEXTS)],
                          lambda ts: [e.ids for e in tok.encode_batch(ts)], tok.token_to_id("<eos>"), w, 500)
    SH.write_manifest(str(data), {s: w[s].close() for s in w}, tok.token_to_id("<eos>"), {})
    cfg = ShnuConfig(vocab_size=tok.get_vocab_size(), n_layers=1, n_heads=2, d_model=32, block_size=16, out_dir=str(tmp_path))
    paths = {}
    for name in ("a", "b"):
        torch.manual_seed(len(name))
        m = ShnuLM(cfg)
        opt = torch.optim.AdamW(m.parameters())
        log = {"train_loss": [3.0], "val_loss": [3.1], "loss_scale": [65536.0]}
        paths[name] = str(tmp_path / f"{name}.pt")
        save_checkpoint(paths[name], m, opt, cfg, E.EXP["train"]["max_steps"], 3.1, log)
    out = str(tmp_path / "o.json")
    assert E.main(["--ckpt", paths["a"], "--baseline", paths["b"], "--data", str(data), "--tokenizer", p,
                   "--out", out, "--windows", "5", "--skip-generation"]) == 0
    r = json.load(open(out))
    fv = r["exp010"]["fineweb_val"]
    assert fv["windows"] == 5 and fv["tokens"] == 5 * 16 and fv["bytes"] > 0
    assert math.isclose(fv["bpb"], fv["mean_ce_nats"] * fv["tokens"] / fv["bytes"] / math.log(2), rel_tol=1e-4)
    assert r["verdict"]["G0"] is True and "G1" in r["verdict"]
