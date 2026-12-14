"""Manifest-verifying inference loader.

``verify_bundle`` checks a run bundle directory (as produced by
``checkpoint_safety.export_run_bundle`` / ``import_run_bundle``) against its
``MANIFEST.json`` **before any file is deserialised**: SHA-256 and size of every
listed file, tokenizer present and hashed, checkpoint architecture vs the config.
Only then does ``load_bundle`` call ``torch.load`` (checkpoints are pickles, so
loading an unverified one is arbitrary-code-execution; this is the gate).

The manifest proves *integrity* (files are what the manifest says). It does not
prove *authenticity* unless the caller pins ``expected_manifest_sha256`` obtained
through a trusted channel.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple

import torch

from .checkpoint_safety import BUNDLE_MANIFEST_NAME, BUNDLE_SCHEMA_VERSION, sha256_file
from .config import ShnuConfig
from .model import ShnuLM
from .tokenizer import load_tokenizer

TOKENIZER_ARCNAME = "tokenizer/shnu_bpe.json"
_ARCH_KEYS = ("n_layers", "n_heads", "n_kv_heads", "d_model", "d_ff",
              "block_size", "vocab_size", "tie_embeddings")


class BundleError(Exception):
    """Bundle failed verification; nothing was loaded."""


def _safe_path(root: str, arcname: str) -> str:
    if os.path.isabs(arcname) or ".." in arcname.replace("\\", "/").split("/"):
        raise BundleError(f"unsafe path in manifest: {arcname!r}")
    return os.path.join(root, arcname)


def verify_bundle(bundle_dir: str, cfg: Optional[ShnuConfig] = None,
                  expected_manifest_sha256: Optional[str] = None) -> dict:
    """Return the manifest if every check passes, else raise ``BundleError``."""
    mpath = os.path.join(bundle_dir, BUNDLE_MANIFEST_NAME)
    if not os.path.isfile(mpath):
        raise BundleError(f"no {BUNDLE_MANIFEST_NAME} in {bundle_dir}: refusing to load unverifiable bundle")
    if expected_manifest_sha256 and sha256_file(mpath) != expected_manifest_sha256:
        raise BundleError("MANIFEST.json sha256 does not match the pinned value")
    try:
        manifest = json.load(open(mpath))
    except ValueError as e:
        raise BundleError(f"MANIFEST.json is not valid JSON: {e}")
    if manifest.get("bundle_schema_version") != BUNDLE_SCHEMA_VERSION:
        raise BundleError(f"unsupported bundle schema {manifest.get('bundle_schema_version')!r}")
    entries = manifest.get("files") or []
    if not entries:
        raise BundleError("manifest lists no files")
    for e in entries:
        p = _safe_path(bundle_dir, e.get("arcname", ""))
        if not os.path.isfile(p):
            raise BundleError(f"manifest lists {e['arcname']} but it is missing")
        if os.path.getsize(p) != e.get("size_bytes"):
            raise BundleError(f"size mismatch for {e['arcname']}")
        if sha256_file(p) != e.get("sha256"):
            raise BundleError(f"sha256 mismatch for {e['arcname']} (file modified or corrupt)")
    names = {e["arcname"] for e in entries}
    if TOKENIZER_ARCNAME not in names:
        raise BundleError("bundle has no hashed tokenizer")
    ckpts = [e for e in entries if e["arcname"].startswith("checkpoints/")]
    if not ckpts:
        raise BundleError("bundle has no checkpoint")
    if cfg is not None:
        for e in ckpts:
            arch = e.get("arch") or {}
            bad = {k: (arch[k], getattr(cfg, k)) for k in _ARCH_KEYS
                   if k in arch and arch[k] != getattr(cfg, k)}
            if bad:
                raise BundleError(f"checkpoint {e['arcname']} architecture mismatch: {bad}")
    return manifest


def load_bundle(bundle_dir: str, cfg: ShnuConfig, device: str = "cpu",
                checkpoint: Optional[str] = None,
                expected_manifest_sha256: Optional[str] = None) -> Tuple[ShnuLM, object, dict]:
    """Verify, then load (model, tokenizer, manifest). ``checkpoint`` is an arcname
    (default: the manifest checkpoint with the highest step)."""
    manifest = verify_bundle(bundle_dir, cfg, expected_manifest_sha256)
    ckpts = [e for e in manifest["files"] if e["arcname"].startswith("checkpoints/")]
    if checkpoint is not None:
        chosen = [e for e in ckpts if e["arcname"] == checkpoint]
        if not chosen:
            raise BundleError(f"{checkpoint} is not a checkpoint in the manifest")
        entry = chosen[0]
    else:
        entry = max(ckpts, key=lambda e: (e.get("step") or -1))
    tok = load_tokenizer(os.path.join(bundle_dir, TOKENIZER_ARCNAME))
    if tok.get_vocab_size() != cfg.vocab_size:
        raise BundleError(f"tokenizer vocab {tok.get_vocab_size()} != config vocab_size {cfg.vocab_size}")
    ck = torch.load(os.path.join(bundle_dir, entry["arcname"]), map_location=device,
                    weights_only=False)             # safe only because hash-verified above
    saved = ck.get("config", {}) or {}
    bad = {k: (saved.get(k), getattr(cfg, k)) for k in _ARCH_KEYS
           if k in saved and saved[k] != getattr(cfg, k)}
    if bad:
        raise BundleError(f"checkpoint config mismatch: {bad}")
    model = ShnuLM(cfg).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), tok, manifest


EXPORT_FILES = ("model.safetensors", "config.json", "tokenizer.json")


def verify_export(export_dir: str, expected_manifest_sha256: Optional[str] = None) -> dict:
    """Verify a ``scripts/export_hf.py`` folder against its ``export_manifest.json``
    (sha256 of model.safetensors, config.json, tokenizer.json) before reading any of it."""
    mpath = os.path.join(export_dir, "export_manifest.json")
    if not os.path.isfile(mpath):
        raise BundleError(f"no export_manifest.json in {export_dir}: refusing to load unverifiable export")
    if expected_manifest_sha256 and sha256_file(mpath) != expected_manifest_sha256:
        raise BundleError("export_manifest.json sha256 does not match the pinned value")
    try:
        manifest = json.load(open(mpath))
    except ValueError as e:
        raise BundleError(f"export_manifest.json is not valid JSON: {e}")
    outs = manifest.get("outputs") or {}
    for name in EXPORT_FILES:
        p = os.path.join(export_dir, name)
        if name not in outs:
            raise BundleError(f"export manifest does not list {name}")
        if not os.path.isfile(p):
            raise BundleError(f"manifest lists {name} but it is missing")
        if sha256_file(p) != outs[name]:
            raise BundleError(f"sha256 mismatch for {name} (file modified or corrupt)")
    return manifest


def load_export(export_dir: str, expected_manifest_sha256: Optional[str] = None,
                device: str = "cpu") -> Tuple[ShnuLM, object, ShnuConfig, dict]:
    """Verify, then load a safetensors export (no pickle involved) -> (model, tokenizer, cfg, manifest)."""
    from safetensors.torch import load_file
    manifest = verify_export(export_dir, expected_manifest_sha256)
    try:
        cfg = ShnuConfig(**json.load(open(os.path.join(export_dir, "config.json"))))
    except (TypeError, ValueError) as e:
        raise BundleError(f"config.json is not a valid ShnuConfig: {e}")
    tok = load_tokenizer(os.path.join(export_dir, "tokenizer.json"))
    if tok.get_vocab_size() != cfg.vocab_size:
        raise BundleError(f"tokenizer vocab {tok.get_vocab_size()} != config vocab_size {cfg.vocab_size}")
    model = ShnuLM(cfg)
    missing, unexpected = model.load_state_dict(
        load_file(os.path.join(export_dir, "model.safetensors")), strict=False)
    if unexpected or [k for k in missing if k != "lm_head.weight"]:
        raise BundleError(f"weights do not match architecture: missing={missing} unexpected={unexpected}")
    return model.to(device).eval(), tok, cfg, manifest
