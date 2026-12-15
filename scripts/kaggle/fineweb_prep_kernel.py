"""Kaggle CPU kernel: build the Phase-3 FineWeb-Edu token shards (configs/fineweb_prep.json).

No GPU quota is used. Inputs: the dataset holding the SHNU tokenizer (found by sha256 anywhere under
/kaggle/input). Output: /kaggle/working/fineweb_shards/{train_*.bin, val_*.bin, manifest.json},
which a later training kernel mounts via kernel_sources. Build with
scripts/kaggle/make_kernel_dir.py --cpu-only.
"""
import hashlib
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/fineweb_shards"

os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
want = json.load(open(f"{REPO}/configs/fineweb_prep.json"))["tokenizer_sha256"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


tok = next((os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs
            if f.endswith(".json") and os.path.getsize(os.path.join(d, f)) < 50_000_000
            and sha(os.path.join(d, f)) == want), None)
if tok is None:
    sys.exit("tokenizer with the pinned sha256 not found under /kaggle/input")
print("tokenizer:", tok, flush=True)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_fineweb.py", "--config", f"{REPO}/configs/fineweb_prep.json",
                     "--tokenizer", tok, "--out", OUT, "--tmp", "/kaggle/temp/dl"]).returncode
subprocess.run(["df", "-h", "/kaggle/working", "/kaggle/temp"], check=False)
print("FINEWEB PREP DONE rc=", rc, flush=True)
sys.exit(rc)
