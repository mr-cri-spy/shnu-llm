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


def _bundle(args):
    from .inference import BundleError, load_bundle, verify_bundle
    from .tokenizer import load_tokenizer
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
    srv = make_server(model, tok, args.host, args.port,
                      Limits(timeout_s=args.timeout, max_new_tokens_cap=args.max_new_tokens_cap),
                      model_label=args.label)
    print(f"serving {args.label!r} on http://{args.host}:{args.port} (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shnu", description="SHNU-LLM research model CLI "
                                "(research model, not an assistant).")
    p.add_argument("--version", action="version", version=f"shnu {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, bundle_required):
        sp.add_argument("--config", default="configs/v0.2.json")
        sp.add_argument("--bundle", required=bundle_required, help="verified run-bundle directory (MANIFEST.json)")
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
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
