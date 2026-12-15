#!/usr/bin/env python3
"""Run PILOT-3.2 (docs/experiments/PILOT-3.2.md) on Hugging Face Jobs, T4 (`t4-small`).

Costs money: HF bills Jobs per minute while Starting/Running ($0.40/h for t4-small per
huggingface.co/pricing, checked 2026-12-15). The hard timeout caps the spend:
60 min -> at most $0.40. Owner approval is required before launching.

  # print the job spec (image, flavor, timeout, command) for `hf jobs run` / the HF MCP tool
  python scripts/hf_jobs/pilot32_job.py --commit <full sha on GitHub> --print-spec
  # validate the exact bootstrap locally on CPU (downloads the pinned tarball, smoke run)
  python scripts/hf_jobs/pilot32_job.py --commit <sha> --local-smoke --workdir <scratch dir>

The job downloads the public repo at the pinned commit (no git needed in the image), runs
scripts/pilot_throughput.py on CUDA, and prints the full report between PILOT32_JSON_BEGIN/END
markers so it survives in the job logs (per-config lines are printed as they finish too).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime"   # torch 2.6 + CUDA 12.4: supports T4 (sm_75)
FLAVOR = "t4-small"
TIMEOUT = "60m"
PRICE_PER_HOUR_USD = 0.40

BOOTSTRAP = r'''
import io, json, os, subprocess, sys, tarfile, urllib.request
SHA = "@@COMMIT@@"
work = os.environ.get("PILOT_WORKDIR", "/tmp/pilot32")
os.makedirs(work, exist_ok=True)
url = "https://codeload.github.com/mr-cri-spy/shnu-llm/tar.gz/" + SHA
data = urllib.request.urlopen(url, timeout=180).read()
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    for m in tf.getmembers():
        p = os.path.normpath(m.name)
        if p.startswith("..") or os.path.isabs(p) or m.issym() or m.islnk():
            raise SystemExit("unsafe tar member: " + m.name)
    tf.extractall(work)
root = os.path.join(work, "shnu-llm-" + SHA)
try:
    import numpy  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy"], check=True)
try:
    subprocess.run(["nvidia-smi"], check=False)
except OSError:
    print("nvidia-smi not available", flush=True)
out = os.path.join(work, "pilot.json")
args = json.loads(os.environ.get("PILOT_ARGS", '["--device", "cuda"]')) + ["--out", out]
subprocess.run([sys.executable, os.path.join(root, "scripts", "pilot_throughput.py"), *args], check=True)
print("PILOT32_JSON_BEGIN", flush=True)
print(open(out).read(), flush=True)
print("PILOT32_JSON_END", flush=True)
'''


def bootstrap(commit: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("commit must be a full 40-hex sha that is already pushed to GitHub")
    return BOOTSTRAP.replace("@@COMMIT@@", commit)


def spec(commit: str) -> dict:
    return {"image": IMAGE, "flavor": FLAVOR, "timeout": TIMEOUT, "name": "shnu-pilot32",
            "command": ["python", "-c", bootstrap(commit)]}


def max_cost_usd(timeout: str = TIMEOUT) -> float:
    m = re.fullmatch(r"(\d+)m", timeout)
    if not m:
        raise ValueError("timeout must look like '60m'")
    return round(int(m.group(1)) / 60 * PRICE_PER_HOUR_USD, 2)


def parse_report(logs: str) -> dict:
    """Extract the JSON report a finished job printed between the markers."""
    a, b = logs.find("PILOT32_JSON_BEGIN"), logs.find("PILOT32_JSON_END")
    if a < 0 or b < 0 or b < a:
        raise ValueError("report markers not found (job unfinished or failed)")
    return json.loads(logs[a + len("PILOT32_JSON_BEGIN"):b])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--commit", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--print-spec", action="store_true")
    g.add_argument("--local-smoke", action="store_true")
    ap.add_argument("--workdir", default=None, help="local smoke only")
    a = ap.parse_args(argv)
    if a.print_spec:
        print(json.dumps({**spec(a.commit), "max_cost_usd": max_cost_usd()}, indent=2))
        return 0
    if not a.workdir:
        raise SystemExit("--local-smoke needs --workdir")
    env = {**os.environ, "PILOT_WORKDIR": a.workdir,
           "PILOT_ARGS": json.dumps(["--device", "cpu", "--smoke", "--configs", "configs/smoke.json",
                                     "--steps", "5", "--warmup", "1"])}
    r = subprocess.run([sys.executable, "-c", bootstrap(a.commit)], env=env, capture_output=True, text=True)
    sys.stdout.write(r.stdout[-2000:]); sys.stderr.write(r.stderr[-2000:])
    if r.returncode == 0:
        rep = parse_report(r.stdout)
        print("local smoke OK:", rep["smoke"], [x["config"] for x in rep["results"]])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
