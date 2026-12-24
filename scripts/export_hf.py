"""Export a SHNU-LLM checkpoint to a Hugging Face-style folder (safetensors).

Output folder:
  model.safetensors  fp32 weights; ``lm_head.weight`` is omitted because it is
                     tied to ``tok_emb.weight`` (re-tied on load)
  config.json        the ShnuConfig the weights were trained with
  tokenizer.json     the SHNU byte-level BPE tokenizer (copied, sha256-checked)
  export_manifest.json  sha256 of every input and output file

The export is verified by loading it back into ``ShnuLM`` and checking that
logits on a fixed input match the original checkpoint exactly.

Usage:
  python scripts/export_hf.py --ckpt exp006_candidate.pt --tokenizer shnu_bpe.json \
      --out hf_export [--expect-ckpt-sha SHA] [--expect-tokenizer-sha SHA]
  python scripts/export_hf.py --ckpt exp016_sft.pt --tokenizer shnu_bpe.json --out shnu_gpt \
      --config-from-ckpt --version shnu-gpt-exp016     # architecture from the checkpoint's own config
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import shnu_llm as S  # noqa: E402

TIED = "lm_head.weight"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_config() -> S.ShnuConfig:
    cfg = S.ShnuConfig(**json.load(open(os.path.join(ROOT, "configs/v0.2.json"))))
    cfg.vocab_size = 16000
    return cfg


def ckpt_config(ck: dict) -> S.ShnuConfig:
    """ShnuConfig from a checkpoint's own ``config`` dict (unknown keys dropped, dropout 0)."""
    raw = ck.get("config") if isinstance(ck, dict) else None
    if not isinstance(raw, dict):
        raise ValueError("checkpoint has no 'config' dict; drop --config-from-ckpt")
    fields = S.ShnuConfig.__dataclass_fields__
    cfg = S.ShnuConfig(**{k: v for k, v in raw.items() if k in fields})
    cfg.dropout = 0.0
    return cfg


def export_state_dict(sd: dict) -> dict:
    """Drop the tied lm_head after checking it really equals the embedding."""
    if TIED in sd:
        if not torch.equal(sd[TIED], sd["tok_emb.weight"]):
            raise ValueError("lm_head.weight differs from tok_emb.weight; weights are not tied")
    return {k: v.detach().contiguous().clone() for k, v in sd.items() if k != TIED}


def load_export(folder: str) -> tuple[S.ShnuConfig, S.ShnuLM]:
    from safetensors.torch import load_file
    cfg = S.ShnuConfig(**json.load(open(os.path.join(folder, "config.json"))))
    m = S.ShnuLM(cfg)
    missing, unexpected = m.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=False)
    if unexpected or [k for k in missing if k != TIED]:
        raise ValueError(f"bad export: missing={missing} unexpected={unexpected}")
    m.eval()
    return cfg, m


def main(argv=None) -> int:
    from safetensors.torch import save_file
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expect-ckpt-sha")
    p.add_argument("--expect-tokenizer-sha")
    p.add_argument("--version", default="v0.2.1", help="written to config.json 'version'")
    p.add_argument("--config-from-ckpt", action="store_true",
                   help="build the architecture from the checkpoint's own 'config' dict instead of configs/v0.2.json")
    a = p.parse_args(argv)

    ck_sha, tok_sha = sha256(a.ckpt), sha256(a.tokenizer)
    for name, got, want in (("checkpoint", ck_sha, a.expect_ckpt_sha), ("tokenizer", tok_sha, a.expect_tokenizer_sha)):
        if want and got != want:
            print(f"{name} sha256 mismatch: got {got}, expected {want}", file=sys.stderr)
            return 2

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt_config(ck) if a.config_from_ckpt else base_config()
    cfg.version = a.version
    sd = ck["model"] if "model" in ck else ck
    ref = S.ShnuLM(cfg)
    ref.load_state_dict(sd)
    ref.eval()

    os.makedirs(a.out, exist_ok=True)
    save_file(export_state_dict(sd), os.path.join(a.out, "model.safetensors"), metadata={"format": "pt", "tied": TIED})
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg.to_dict() if hasattr(cfg, "to_dict") else cfg.__dict__, f, indent=2, sort_keys=True)
    shutil.copyfile(a.tokenizer, os.path.join(a.out, "tokenizer.json"))

    _, m = load_export(a.out)
    x = torch.arange(64).remainder(cfg.vocab_size).unsqueeze(0)
    with torch.no_grad():
        same = torch.equal(ref(x)[0], m(x)[0])
    if not same:
        print("round-trip logits differ", file=sys.stderr)
        return 3

    manifest = {
        "inputs": {"checkpoint_sha256": ck_sha, "tokenizer_sha256": tok_sha},
        "outputs": {f: sha256(os.path.join(a.out, f)) for f in ("model.safetensors", "config.json", "tokenizer.json")},
        "n_params": sum(t.numel() for t in m.parameters()),
        "roundtrip_logits_equal": same,
    }
    with open(os.path.join(a.out, "export_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
