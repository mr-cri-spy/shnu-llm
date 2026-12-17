"""Muon optimizer and WSD schedule (src/shnu_llm/optim.py) plus their train() wiring."""
import copy
import math

import numpy as np
import pytest
import torch

import shnu_llm as S
from shnu_llm.data import PackedDataset
from shnu_llm.optim import (
    MuonAdamW, build_optimizer, lr_at, split_muon_params, wsd_lr, zeropower_via_newtonschulz5,
)


def tiny_cfg(tmp_path=None, **kw):
    base = dict(vocab_size=64, n_layers=2, n_heads=2, d_model=32, block_size=16, batch_size=4,
                max_steps=30, warmup_steps=3, lr=3e-3, eval_interval=1000, eval_iters=2,
                checkpoint_interval=1000, log_interval=1000, dtype="float32",
                out_dir=str(tmp_path / "run") if tmp_path else "unused")
    base.update(kw)
    return S.ShnuConfig(**base)


def datasets():
    rng = np.random.default_rng(0)
    pattern = rng.integers(0, 64, size=37)
    ids = np.tile(pattern, 200).astype(np.int64)  # learnable periodic stream
    return {"train": PackedDataset(ids[:6000], 16, "cpu"), "val": PackedDataset(ids[6000:], 16, "cpu")}


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (48, 48)])
def test_newton_schulz_orthogonalizes(shape):
    torch.manual_seed(0)
    G = torch.randn(*shape)
    X = zeropower_via_newtonschulz5(G)
    assert X.shape == G.shape and X.dtype == G.dtype
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.5 and sv.max() < 1.5
    with pytest.raises(ValueError):
        zeropower_via_newtonschulz5(torch.randn(5))


def test_param_split_covers_each_parameter_once():
    model = S.ShnuLM(tiny_cfg())
    muon, decay, no_decay = split_muon_params(model)
    ids = [id(p) for p in muon + decay + no_decay]
    assert len(ids) == len(set(ids))
    unique = {id(p) for p in model.parameters()}
    assert set(ids) == unique
    assert all(p.ndim == 2 for p in muon) and all(p.ndim == 1 for p in no_decay)
    assert any(p is model.tok_emb.weight for p in decay)       # tied embedding / head stays AdamW
    assert not any(p is model.tok_emb.weight for p in muon)
    block_ids = {id(p) for p in model.blocks.parameters()}
    assert all(id(p) in block_ids for p in muon)


def test_default_options_are_the_v02_recipe():
    cfg = tiny_cfg()
    model = S.ShnuLM(cfg)
    opt = build_optimizer(model, cfg)
    ref = S.configure_optimizer(model, cfg)
    assert type(opt) is torch.optim.AdamW
    assert [len(g["params"]) for g in opt.param_groups] == [len(g["params"]) for g in ref.param_groups]
    for step in range(0, cfg.max_steps + 5):
        assert lr_at(step, cfg) == S.get_lr(step, cfg)


def test_default_train_checkpoint_has_no_new_keys(tmp_path):
    cfg = tiny_cfg(tmp_path, max_steps=4)
    torch.manual_seed(0)
    S.train(S.ShnuLM(cfg), datasets(), cfg, "cpu", verbose=False)
    ck = torch.load(tmp_path / "run" / "checkpoints" / "checkpoint_latest.pt", weights_only=False)
    assert "train_options" not in ck


def test_adamw_branch_matches_torch_adamw():
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(8, 4))
    b1 = torch.nn.Parameter(torch.randn(4))
    w2 = torch.nn.Parameter(w1.detach().clone())
    b2 = torch.nn.Parameter(b1.detach().clone())
    ours = MuonAdamW([{"params": [w1], "weight_decay": 0.1}, {"params": [b1], "weight_decay": 0.0}],
                     lr=1e-2, betas=(0.9, 0.95))
    ref = torch.optim.AdamW([{"params": [w2], "weight_decay": 0.1}, {"params": [b2], "weight_decay": 0.0}],
                            lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
    for k in range(5):
        g = torch.Generator().manual_seed(k)
        gw, gb = torch.randn(8, 4, generator=g), torch.randn(4, generator=g)
        w1.grad, w2.grad, b1.grad, b2.grad = gw.clone(), gw.clone(), gb.clone(), gb.clone()
        ours.step()
        ref.step()
    assert torch.allclose(w1, w2, atol=1e-6) and torch.allclose(b1, b2, atol=1e-6)


def test_muon_update_rms_matches_adamw_scale():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.zeros(96, 32))
    opt = MuonAdamW([{"params": [w], "use_muon": True, "weight_decay": 0.0, "momentum": 0.0}], lr=1.0)
    w.grad = torch.randn(96, 32)
    opt.step()
    rms = w.detach().pow(2).mean().sqrt().item()
    assert 0.1 < rms < 0.3  # 0.2 * sqrt(max dim) * RMS(orthogonal) ~= 0.2


def test_muon_rejects_non_matrix_params():
    with pytest.raises(ValueError):
        MuonAdamW([{"params": [torch.nn.Parameter(torch.zeros(4))], "use_muon": True}])


def test_muon_state_dict_round_trip_resumes_exactly():
    cfg = tiny_cfg()
    torch.manual_seed(0)
    model = S.ShnuLM(cfg)
    x = torch.randint(0, 64, (4, 16), generator=torch.Generator().manual_seed(1))

    def run(m, o, n):
        for _ in range(n):
            o.zero_grad(set_to_none=True)
            _, loss = m(x, x)
            loss.backward()
            o.step()

    a = copy.deepcopy(model)
    oa = build_optimizer(a, cfg, "muon")
    run(a, oa, 6)

    b = copy.deepcopy(model)
    ob = build_optimizer(b, cfg, "muon")
    run(b, ob, 3)
    state, opt_state = copy.deepcopy(b.state_dict()), copy.deepcopy(ob.state_dict())
    c = S.ShnuLM(cfg)
    c.load_state_dict(state)
    oc = build_optimizer(c, cfg, "muon")
    oc.load_state_dict(opt_state)
    run(c, oc, 3)
    for pa, pc in zip(a.parameters(), c.parameters()):
        assert torch.equal(pa, pc)


def test_train_with_muon_and_wsd_learns_and_guards_resume(tmp_path):
    cfg = tiny_cfg(tmp_path, max_steps=40)
    torch.manual_seed(0)
    model = S.ShnuLM(cfg)
    ds = datasets()
    gen = torch.Generator().manual_seed(0)
    x, y = ds["val"].get_batch(8, gen)
    with torch.no_grad():
        before = model(x, y)[1].item()
    res = S.train(model, ds, cfg, "cpu", verbose=False, optimizer="muon", lr_schedule="wsd")
    assert math.isfinite(res["final_val_loss"]) and res["final_val_loss"] < before - 0.5
    ck_path = tmp_path / "run" / "checkpoints" / "checkpoint_latest.pt"
    ck = torch.load(ck_path, weights_only=False)
    assert ck["train_options"]["optimizer"] == "muon" and ck["train_options"]["lr_schedule"] == "wsd"
    with pytest.raises(ValueError, match="cannot resume"):
        S.train(S.ShnuLM(cfg), ds, cfg, "cpu", resume_from=str(ck_path), verbose=False)


def test_unknown_options_fail_before_training(tmp_path):
    cfg = tiny_cfg(tmp_path)
    with pytest.raises(ValueError):
        S.train(S.ShnuLM(cfg), datasets(), cfg, "cpu", verbose=False, optimizer="sgd")
    with pytest.raises(ValueError):
        S.train(S.ShnuLM(cfg), datasets(), cfg, "cpu", verbose=False, lr_schedule="step")


def test_wsd_schedule_shape():
    cfg = tiny_cfg(max_steps=100, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
    lrs = [wsd_lr(s, cfg, 0.2) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert all(v == 1.0 for v in lrs[10:80])                        # stable phase
    assert all(a >= b for a, b in zip(lrs[80:], lrs[81:]))           # monotone decay
    assert lrs[99] == pytest.approx(0.1 + 0.9 * (1 - math.sqrt(19 / 20)))
    assert wsd_lr(100, cfg) == pytest.approx(0.1)
    lin = [wsd_lr(s, cfg, 0.2, "linear") for s in range(80, 100)]
    assert lin[10] == pytest.approx(0.1 + 0.9 * 0.5)
    # the stable phase does not depend on the final step count
    longer = tiny_cfg(max_steps=1000, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
    assert [wsd_lr(s, longer, 0.2) for s in range(80)] == lrs[:80]
    with pytest.raises(ValueError):
        wsd_lr(5, cfg, 0.0)
    with pytest.raises(ValueError):
        wsd_lr(5, cfg, 0.2, "cubic")
