"""Start-weights fingerprint: recorded at step 0, carried on resume, verifiable from the config."""
import os

import torch

import shnu_llm as S
from shnu_llm.provenance import state_dict_sha256, verify_random_init
from shnu_llm.training import save_checkpoint, train


def _tiny_cfg(tmp_path, **kw):
    base = dict(vocab_size=64, block_size=16, n_layers=1, n_heads=2, n_kv_heads=2, d_model=32, d_ff=64,
                batch_size=2, grad_accum_steps=1, max_steps=4, warmup_steps=1, eval_interval=2,
                eval_iters=1, checkpoint_interval=2, sample_interval=10_000, log_interval=10_000,
                dtype="float32", out_dir=str(tmp_path / "run"), seed=7)
    base.update(kw)
    return S.ShnuConfig(**base)


class _DS:
    def __init__(self, n=512, vocab=64):
        self.data = torch.randint(0, vocab, (n,), generator=torch.Generator().manual_seed(0))

    def get_batch(self, batch_size, gen):
        ix = torch.randint(0, len(self.data) - 17, (batch_size,), generator=gen)
        x = torch.stack([self.data[i:i + 16] for i in ix])
        y = torch.stack([self.data[i + 1:i + 17] for i in ix])
        return x, y


def _model(cfg):
    S.set_seed(cfg.seed)
    return S.ShnuLM(cfg)


def test_hash_is_deterministic_and_sensitive():
    sd = {"a": torch.arange(4, dtype=torch.float32), "b": torch.zeros(2, 2)}
    h = state_dict_sha256(sd)
    assert h == state_dict_sha256({k: v.clone() for k, v in sd.items()})
    sd2 = dict(sd, a=sd["a"].clone())
    sd2["a"][0] = 1e-7
    assert state_dict_sha256(sd2) != h
    # a torch.compile-wrapped model hashes the same as the plain one
    assert state_dict_sha256({"_orig_mod." + k: v for k, v in sd.items()}) == h


def test_fresh_run_records_fingerprint_that_verifies(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    model = _model(cfg)
    expected = state_dict_sha256(model.state_dict())
    train(model, {"train": _DS(), "val": _DS()}, cfg, "cpu", verbose=False)
    ckpt = torch.load(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"),
                      map_location="cpu", weights_only=False)
    prov = ckpt["provenance"]
    assert prov["start_state_sha256"] == expected
    assert prov["pretrained_llm_weights"] is None
    assert verify_random_init(cfg, prov["start_state_sha256"])["match"]


def test_resume_keeps_original_fingerprint(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    model = _model(cfg)
    train(model, {"train": _DS(), "val": _DS()}, cfg, "cpu", verbose=False)
    ckdir = os.path.join(cfg.out_dir, "checkpoints")
    first = torch.load(os.path.join(ckdir, "checkpoint_step_000002.pt"), map_location="cpu", weights_only=False)
    cfg2 = _tiny_cfg(tmp_path, max_steps=6)
    train(_model(cfg2), {"train": _DS(), "val": _DS()}, cfg2, "cpu", verbose=False,
          resume_from=os.path.join(ckdir, "checkpoint_step_000002.pt"))
    resumed = torch.load(os.path.join(ckdir, "checkpoint_latest.pt"), map_location="cpu", weights_only=False)
    assert resumed["step"] == 6
    assert resumed["provenance"] == first["provenance"]


def test_finetune_from_other_weights_does_not_verify_as_random_init(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    model = _model(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)  # stands in for loading an earlier checkpoint before fine-tuning
    train(model, {"train": _DS(), "val": _DS()}, cfg, "cpu", verbose=False)
    ckpt = torch.load(os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt"),
                      map_location="cpu", weights_only=False)
    assert not verify_random_init(cfg, ckpt["provenance"]["start_state_sha256"])["match"]


def test_save_checkpoint_without_provenance_is_unchanged(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    model = _model(cfg)
    opt = torch.optim.AdamW(model.parameters())
    path = str(tmp_path / "c.pt")
    save_checkpoint(path, model, opt, cfg, 0, float("inf"), {})
    assert "provenance" not in torch.load(path, map_location="cpu", weights_only=False)


def test_time_budget_stop_and_resume_keep_fingerprint(tmp_path):
    """A wall-clock stop (Kaggle session limit) must keep the fingerprint, including after resume."""
    cfg = _tiny_cfg(tmp_path, max_steps=6)
    model = _model(cfg)
    expected = state_dict_sha256(model.state_dict())
    ds = {"train": _DS(), "val": _DS()}
    out = train(model, ds, cfg, "cpu", verbose=False, max_wall_seconds=0.0)
    assert out["stopped"] == "time_budget"
    latest = os.path.join(cfg.out_dir, "checkpoints", "checkpoint_latest.pt")
    stopped = torch.load(latest, map_location="cpu", weights_only=False)
    assert stopped["provenance"]["start_state_sha256"] == expected

    resumed = _model(cfg)
    train(resumed, ds, cfg, "cpu", verbose=False, resume_from=latest)
    final = torch.load(latest, map_location="cpu", weights_only=False)
    assert final["step"] == cfg.max_steps
    assert final["provenance"]["start_state_sha256"] == expected
    assert verify_random_init(cfg, expected)["match"]


def test_scalar_tensors_hash():
    assert len(state_dict_sha256({"counter": torch.tensor(1), "w": torch.ones(2)})) == 64
