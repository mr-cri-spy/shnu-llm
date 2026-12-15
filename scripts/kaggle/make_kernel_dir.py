#!/usr/bin/env python3
"""Build a push-ready **private** Kaggle GPU kernel directory from a template in scripts/kaggle/.

  python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/pilot32_kernel.py \
      --commit <full 40-hex sha already pushed to GitHub> --owner <kaggle user> --slug shnu-pilot32 \
      --out <empty dir> [--dataset <user>/<dataset> ...] [--kernel-source <user>/<kernel> ...]
  kaggle kernels push -p <dir>

Fixed: is_private=true; by default enable_gpu=true, machine_shape=NvidiaTeslaT4 (--cpu-only for data jobs) (keeps numbers
comparable with the documented v0.2.0 T4 runs), enable_internet=true (the kernel git-clones the
repo at the pinned commit). The template's "@@COMMIT@@" placeholder is replaced by the full sha.
Fields follow the kaggle-cli kernels_metadata docs (id, title, code_file, language, kernel_type,
is_private, enable_gpu, enable_internet, machine_shape, *_sources).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

PLACEHOLDER = '"@@COMMIT@@"'
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{3,48}[a-z0-9]$")
SOURCE_RE = re.compile(r"^[A-Za-z0-9_-]+/[a-z0-9][a-z0-9-]*$")


def build(kernel_path: str, commit: str, owner: str, slug: str, out_dir: str,
          datasets=(), kernel_sources=(), cpu_only: bool = False, values=None) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full 40-hex sha (pushed to GitHub before the kernel runs)")
    if not SLUG_RE.match(slug):
        raise ValueError("slug must be lowercase letters/digits/dashes, 5-50 chars")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", owner):
        raise ValueError("invalid Kaggle owner")
    for s in (*datasets, *kernel_sources):
        if not SOURCE_RE.match(s):
            raise ValueError(f"invalid source {s!r} (want owner/slug)")
    src = open(kernel_path).read()
    if src.count(PLACEHOLDER) != 1:
        raise ValueError("kernel template must contain exactly one COMMIT = \"@@COMMIT@@\" placeholder")
    for name, val in (values or {}).items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or name == "COMMIT":
            raise ValueError(f"invalid placeholder name {name!r}")
        ph = f'"@@{name}@@"'
        if src.count(ph) != 1:
            raise ValueError(f"template must contain exactly one {ph}")
        src = src.replace(ph, json.dumps(str(val)))
    left = re.findall(r'"@@(?!COMMIT@@)[A-Z0-9_]+@@"', src)
    if left:
        raise ValueError(f"unset placeholders: {left}")
    os.makedirs(out_dir, exist_ok=True)
    if os.listdir(out_dir):
        raise ValueError(f"{out_dir} is not empty")
    with open(os.path.join(out_dir, "kernel.py"), "w") as f:
        f.write(src.replace(PLACEHOLDER, f'"{commit}"'))
    meta = {
        "id": f"{owner}/{slug}",
        "title": slug.replace("-", " "),          # Kaggle derives the slug from the title
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false" if cpu_only else "true",
        "enable_internet": "true",
        "dataset_sources": list(datasets),
        "competition_sources": [],
        "kernel_sources": list(kernel_sources),
        "model_sources": [],
    }
    if not cpu_only:
        meta["machine_shape"] = "NvidiaTeslaT4"
    with open(os.path.join(out_dir, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--owner", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--kernel-source", action="append", default=[])
    ap.add_argument("--cpu-only", action="store_true",
                    help="CPU kernel (no GPU quota used), e.g. for data preparation")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help='replace the template placeholder "@@NAME@@" (string) with VALUE')
    a = ap.parse_args(argv)
    values = dict(kv.split("=", 1) for kv in a.set)
    meta = build(a.kernel, a.commit, a.owner, a.slug, a.out, a.dataset, a.kernel_source, a.cpu_only, values)
    print(json.dumps(meta, indent=2))
    print(f"next: kaggle kernels push -p {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
