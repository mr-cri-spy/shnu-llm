"""SHNU -> Hugging Face Llama mapping (src/shnu_llm/llama_compat.py, scripts/export_llama.py)."""
import importlib.util
import json
import os
from dataclasses import asdict

import pytest
import torch

import shnu_llm as S
from shnu_llm.llama_compat import (
    llama_config, reference_forward, rope_permutation, to_llama_state_dict,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfg_of(**kw):
    base = dict(vocab_size=64, n_layers=2, n_heads=4, d_model=32, block_size=24)
    base.update(kw)
    return S.ShnuConfig(**base)


def random_model(cfg, seed=0):
    torch.manual_seed(seed)
    m = S.ShnuLM(cfg)
    with torch.no_grad():  # move norms off 1.0 so a wrong mapping cannot hide
        for n, p in m.named_parameters():
            if p.ndim == 1:
                p.add_(0.1 * torch.randn_like(p))
    return m.eval()


def test_rope_permutation_is_even_then_odd():
    assert rope_permutation(8).tolist() == [0, 2, 4, 6, 1, 3, 5, 7]
    assert sorted(rope_permutation(64).tolist()) == list(range(64))
    with pytest.raises(ValueError):
        rope_permutation(7)


@pytest.mark.parametrize("kw", [{}, {"n_kv_heads": 2}, {"n_kv_heads": 1, "n_heads": 4},
                                {"n_heads": 2, "d_model": 48}])
def test_mapped_weights_reproduce_shnu_logits(kw):
    cfg = cfg_of(**kw)
    m = random_model(cfg)
    lsd = to_llama_state_dict(m.state_dict(), cfg)
    lcfg = llama_config(cfg, 2, 3, 0)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = m(x)[0]
    got = reference_forward(lsd, lcfg, x)
    assert (ref - got).abs().max() < 1e-4


def test_without_the_permutation_logits_differ():
    # guards the test above: the reference really uses half-split RoPE. With the default
    # 0.02 init, attention barely moves the logits, so its weights are scaled up first.
    cfg = cfg_of()
    m = random_model(cfg)
    with torch.no_grad():
        for blk in m.blocks:
            blk.attn.q_proj.weight.mul_(20)
            blk.attn.k_proj.weight.mul_(20)
            blk.attn.v_proj.weight.mul_(10)
            blk.attn.o_proj.weight.mul_(10)
    lcfg = llama_config(cfg, 2, 3, 0)
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = m(x)[0]
    lsd = to_llama_state_dict(m.state_dict(), cfg)
    right = (ref - reference_forward(lsd, lcfg, x)).abs().max()
    for i in range(cfg.n_layers):
        lsd[f"model.layers.{i}.self_attn.q_proj.weight"] = m.blocks[i].attn.q_proj.weight.detach()
        lsd[f"model.layers.{i}.self_attn.k_proj.weight"] = m.blocks[i].attn.k_proj.weight.detach()
    wrong = (ref - reference_forward(lsd, lcfg, x)).abs().max()
    assert right < 1e-4
    assert wrong > 1e-2


def test_names_config_and_tie_checks():
    cfg = cfg_of(n_kv_heads=2)
    m = random_model(cfg)
    lsd = to_llama_state_dict(m.state_dict(), cfg)
    assert "lm_head.weight" not in lsd and "model.embed_tokens.weight" in lsd
    assert len(lsd) == 2 + 9 * cfg.n_layers
    c = llama_config(cfg, 2, 3, 0)
    assert c["architectures"] == ["LlamaForCausalLM"] and c["tie_word_embeddings"] is True
    assert (c["num_key_value_heads"], c["intermediate_size"], c["head_dim"]) == (2, cfg.d_ff, cfg.head_dim)
    sd = dict(m.state_dict())
    sd["lm_head.weight"] = sd["lm_head.weight"].clone() + 1
    with pytest.raises(ValueError, match="not tied"):
        to_llama_state_dict(sd, cfg)
    sd = dict(m.state_dict())
    sd["blocks.0.extra.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unmapped"):
        to_llama_state_dict(sd, cfg)


def _script():
    spec = importlib.util.spec_from_file_location("export_llama", os.path.join(ROOT, "scripts", "export_llama.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_script_end_to_end(tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("tokenizers")
    texts = ["the quick brown fox jumps over the lazy dog " * 5] * 20
    tok_path = tmp_path / "tok" / "shnu_bpe.json"
    tok = S.train_tokenizer(iter(texts), 300, str(tok_path))
    cfg = cfg_of(vocab_size=tok.get_vocab_size(), n_kv_heads=2)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(asdict(cfg)))
    m = random_model(cfg)
    ck = tmp_path / "ck.pt"
    torch.save({"model": m.state_dict(), "config": asdict(cfg), "step": 3}, ck)
    out = tmp_path / "out"
    ex = _script()
    assert ex.main(["--ckpt", str(ck), "--tokenizer", str(tok_path), "--out", str(out),
                    "--config", str(cfg_path)]) == 0
    man = json.loads((out / "export_manifest.json").read_text())
    assert man["verification"]["reference_forward_max_abs_diff"] <= 1e-4
    for f in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json"):
        assert man["outputs"][f] == ex.sha256(str(out / f))
    lc = json.loads((out / "config.json").read_text())
    assert lc["eos_token_id"] == tok.token_to_id("<eos>")
    from safetensors.torch import load_file
    loaded = load_file(str(out / "model.safetensors"))
    x = torch.randint(0, cfg.vocab_size, (1, 16), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert (m(x)[0] - reference_forward(loaded, lc, x)).abs().max() < 1e-4
    # refuses a non-empty output folder and a mismatched architecture
    assert ex.main(["--ckpt", str(ck), "--tokenizer", str(tok_path), "--out", str(out),
                    "--config", str(cfg_path)]) == 2
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**asdict(cfg), "n_layers": 3}))
    assert ex.main(["--ckpt", str(ck), "--tokenizer", str(tok_path), "--out", str(tmp_path / "o2"),
                    "--config", str(other)]) == 2


def test_transformers_llama_matches_when_installed(tmp_path):
    transformers = pytest.importorskip("transformers")
    from safetensors.torch import save_file
    cfg = cfg_of(n_kv_heads=2)
    m = random_model(cfg)
    lsd = to_llama_state_dict(m.state_dict(), cfg)
    save_file(lsd, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(llama_config(cfg, 2, 3, 0)))
    hf = transformers.LlamaForCausalLM.from_pretrained(str(tmp_path), torch_dtype=torch.float32).eval()
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert (m(x)[0] - hf(x).logits).abs().max() < 1e-4
