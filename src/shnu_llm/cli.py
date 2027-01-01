"""``shnu`` console entry point: info / generate / eval.

Every command that touches weights goes through the manifest-verifying loader
(``inference.load_bundle``). ``shnu eval`` is the fixed-prompt greedy generation +
repetition check; full perplexity evaluation stays in ``evaluation/evaluate.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from . import __version__


def _load_cfg(path: str):
    from .config import ShnuConfig
    return ShnuConfig(**json.load(open(path)))


def _fetch_hf_export(repo_id: str, revision=None) -> str:
    """Download a scripts/export_hf.py folder from the Hugging Face Hub (private repos read HF_TOKEN)
    and return its local path. Only the export files are fetched; load_export then checks every
    file against export_manifest.json, so a tampered download is refused."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit("shnu: --hf-repo needs huggingface_hub (pip install huggingface_hub)")
    from .inference import EXPORT_FILES
    return snapshot_download(repo_id, revision=revision, repo_type="model",
                             allow_patterns=list(EXPORT_FILES) + ["export_manifest.json"])


def _bundle(args):
    from .inference import BundleError, load_bundle, verify_bundle
    from .tokenizer import load_tokenizer
    if getattr(args, "hf_repo", None):
        if getattr(args, "export", None):
            raise SystemExit("shnu: use --export or --hf-repo, not both")
        args.export = _fetch_hf_export(args.hf_repo, args.hf_revision)
    if getattr(args, "export", None):
        from .inference import load_export
        try:
            model, tok, cfg, man = load_export(args.export, args.manifest_sha256)
        except BundleError as e:
            raise SystemExit(f"shnu: refusing to load export: {e}")
        return cfg, model, tok, man
    if not args.bundle:
        raise SystemExit("shnu: one of --bundle or --export is required")
    cfg = _load_cfg(args.config)
    try:
        verify_bundle(args.bundle, None, args.manifest_sha256)         # integrity first
        tok = load_tokenizer(os.path.join(args.bundle, "tokenizer", "shnu_bpe.json"))
        cfg.vocab_size = tok.get_vocab_size()
        model, tok, man = load_bundle(args.bundle, cfg, "cpu", args.checkpoint,
                                      args.manifest_sha256)
    except BundleError as e:
        raise SystemExit(f"shnu: refusing to load bundle: {e}")
    return cfg, model, tok, man


def cmd_info(args) -> int:
    from .checkpoint_safety import expected_param_count
    cfg = _load_cfg(args.config)
    info = {"shnu_llm_version": __version__, "config": args.config,
            "arch": {k: getattr(cfg, k) for k in ("n_layers", "n_heads", "n_kv_heads", "d_model",
                                                  "d_ff", "block_size", "vocab_size")},
            "expected_params": expected_param_count(cfg)}
    if args.bundle:
        from .inference import BundleError, verify_bundle
        try:
            man = verify_bundle(args.bundle, None, args.manifest_sha256)
        except BundleError as e:
            raise SystemExit(f"shnu: bundle verification failed: {e}")
        info["bundle"] = {"verified": True, "files": [
            {k: e.get(k) for k in ("arcname", "size_bytes", "sha256", "step")} for e in man["files"]]}
    if getattr(args, "hf_repo", None) and not getattr(args, "export", None):
        args.export = _fetch_hf_export(args.hf_repo, args.hf_revision)
    if getattr(args, "export", None):
        from .inference import BundleError, verify_export
        try:
            man = verify_export(args.export, args.manifest_sha256)
        except BundleError as e:
            raise SystemExit(f"shnu: export verification failed: {e}")
        info["export"] = {"verified": True, "outputs": man.get("outputs"), "n_params": man.get("n_params")}
    print(json.dumps(info, indent=2))
    return 0


def cmd_generate(args) -> int:
    from .generation import sample_text
    cfg, model, tok, _ = _bundle(args)
    eos = tok.token_to_id("<eos>")
    if args.use_cache:
        import torch
        ids = tok.encode(args.prompt).ids or [tok.token_to_id("<bos>")]
        out = model.generate(torch.tensor([ids]), args.max_new_tokens, temperature=args.temperature,
                             top_k=args.top_k, top_p=args.top_p, eos_id=eos, use_cache=True,
                             repetition_penalty=args.repetition_penalty)
        text = tok.decode(out[0].tolist())
    else:
        text = sample_text(model, tok, cfg, "cpu", args.prompt, args.max_new_tokens,
                           temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, eos_id=eos,
                           repetition_penalty=args.repetition_penalty)
    print(text)
    return 0


def cmd_eval(args) -> int:
    from .evaluation import evaluate_generation
    cfg, model, tok, _ = _bundle(args)
    spec = json.load(open(args.prompts))
    res = evaluate_generation(model, tok, cfg, "cpu", spec["prompts"],
                              spec.get("max_new_tokens", 80), eos_id=tok.token_to_id("<eos>"))
    reps = [g["repetition"]["repeated_ngram_frac"] for g in res]
    print(json.dumps({"n_prompts": len(res),
                      "mean_repeated_ngram_frac": round(sum(reps) / max(1, len(reps)), 4),
                      "generation": res}, indent=2))
    return 0


def cmd_serve(args) -> int:
    from .server import Limits, make_server
    _, model, tok, _ = _bundle(args)
    caller = None
    if args.tool_model:
        from .open_model import load_tool_caller
        caller = load_tool_caller(args.tool_model, revision=args.tool_model_revision, adapter=args.tool_adapter,
                                  device=args.tool_device, label=args.tool_label)
    elif args.tool_adapter:
        raise SystemExit("--tool-adapter needs --tool-model")
    srv = make_server(model, tok, args.host, args.port,
                      Limits(timeout_s=args.timeout, max_new_tokens_cap=args.max_new_tokens_cap),
                      model_label=args.label, tool_caller=caller)
    print(f"serving {args.label!r} on http://{args.host}:{args.port} (Ctrl-C to stop)"
          + (f", tool calls by {caller.label!r}" if caller else ""))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_bundle(args) -> int:
    """Copy checkpoint + tokenizer into a bundle dir and write MANIFEST.json (sha256 + size).

    Integrity only: this hashes what you give it. Weights are never committed to git.
    """
    import shutil
    from .checkpoint_safety import build_bundle_manifest
    if os.path.exists(os.path.join(args.out, "MANIFEST.json")) and not args.overwrite:
        raise SystemExit("shnu: MANIFEST.json already exists in --out (use --overwrite)")
    for p in (args.checkpoint_file, args.tokenizer):
        if not os.path.isfile(p):
            raise SystemExit(f"shnu: no such file: {p}")
    name = os.path.basename(args.checkpoint_file)
    os.makedirs(os.path.join(args.out, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "tokenizer"), exist_ok=True)
    shutil.copyfile(args.checkpoint_file, os.path.join(args.out, "checkpoints", name))
    shutil.copyfile(args.tokenizer, os.path.join(args.out, "tokenizer", "shnu_bpe.json"))
    man = build_bundle_manifest(args.out, dataset=args.dataset, checkpoints=[name],
                                include_status=False)
    ck = [e for e in man["files"] if e["arcname"].startswith("checkpoints/")]
    if not ck or not ck[0].get("checkpoint_valid"):
        raise SystemExit("shnu: checkpoint failed inspection (not a valid SHNU checkpoint); no manifest written")
    with open(os.path.join(args.out, "MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=2)
    print(json.dumps({"bundle": args.out, "files": len(man["files"])}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shnu", description="SHNU-LLM research model CLI "
                                "(research model, not an assistant).")
    p.add_argument("--version", action="version", version=f"shnu {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, bundle_required):
        sp.add_argument("--config", default="configs/v0.2.json")
        sp.add_argument("--bundle", required=False, help="verified run-bundle directory (MANIFEST.json)")
        sp.add_argument("--export", default=None, help="safetensors export folder from scripts/export_hf.py (pickle-free; export_manifest.json verified)")
        sp.add_argument("--hf-repo", default=None, help="Hugging Face model repo holding a scripts/export_hf.py "
                        "folder, e.g. Kirancrispy/shnu-gpt (private repos read HF_TOKEN); loaded like --export")
        sp.add_argument("--hf-revision", default=None, help="pin a commit sha or tag of --hf-repo (recommended)")
        sp.add_argument("--manifest-sha256", default=None, help="pin MANIFEST.json hash (authenticity)")
        sp.add_argument("--checkpoint", default=None, help="checkpoint arcname, default highest step")

    s = sub.add_parser("info", help="show config/param count; verify a bundle if given")
    common(s, False); s.set_defaults(fn=cmd_info)
    s = sub.add_parser("generate", help="generate text from a verified bundle")
    common(s, True)
    s.add_argument("--prompt", required=True)
    s.add_argument("--max-new-tokens", type=int, default=100)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--top-p", type=float, default=None)
    s.add_argument("--repetition-penalty", type=float, default=1.2,
                   help="1.0 disables; 1.2 default per EXP-002/003 (docs/experiments/EXP-003_RESULTS.md)")
    s.add_argument("--use-cache", action="store_true", help="KV-cache decoding")
    s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("eval", help="fixed-prompt greedy generation + repetition metric")
    common(s, True)
    s.add_argument("--prompts", default="evaluation/eval_prompts.json")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("serve", help="stdlib HTTP server (/health, /generate) over a verified bundle")
    common(s, True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--timeout", type=float, default=30.0)
    s.add_argument("--max-new-tokens-cap", type=int, default=256)
    s.add_argument("--label", default="unlabelled", help="shown in /health and responses, e.g. 'smoke-size, random-init'")
    s.add_argument("--tool-model", default=None, help="tool-call model behind /chat (local folder or HF repo id, "
                   "e.g. Qwen/Qwen2.5-0.5B-Instruct); it only writes calls and hand-offs, SHNU writes the words")
    s.add_argument("--tool-model-revision", default=None, help="pin a commit of --tool-model (recommended)")
    s.add_argument("--tool-adapter", default=None, help="LoRA adapter .pt from scripts/run_exp032.py, merged into --tool-model")
    s.add_argument("--tool-device", default="cpu")
    s.add_argument("--tool-label", default=None)
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("bundle", help="build a MANIFEST.json-hashed bundle from a checkpoint + tokenizer")
    s.add_argument("--checkpoint-file", required=True)
    s.add_argument("--tokenizer", required=True, help="tokenizer json (stored as tokenizer/shnu_bpe.json)")
    s.add_argument("--out", required=True)
    s.add_argument("--dataset", default="unspecified")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_bundle)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
