"""Kaggle GPU kernel for EXP-005 (see docs/experiments/EXP-005.md).

Pushed with COMMIT replaced by the registration commit. Clones the public repo at that commit,
locates the owner's inputs by SHA-256 (not by path), trains both arms on GPU and leaves the
fine-tuned weights + logs in /kaggle/working for download. Scoring happens on CPU elsewhere.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/exp005"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find(pattern, want_sha):
    for p in sorted(glob.glob(pattern, recursive=True)):
        if os.path.getsize(p) > 10_000 and sha256(p) == want_sha:
            return p
    raise SystemExit(f"no input matching {pattern} with sha256 {want_sha}")


subprocess.run(["nvidia-smi"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
try:
    import tokenizers  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers"], check=True)

exp = json.load(open(f"{REPO}/configs/exp005.json"))
train = find("/kaggle/input/**/wikitext103_train_v16000.npy", exp["data"]["train"]["sha256"])
ckpt = find("/kaggle/input/**/checkpoint_latest.pt", exp["base_checkpoint"]["sha256"])
print("train:", train, "\nckpt:", ckpt, flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump({"commit": COMMIT, "train": train, "ckpt": ckpt}, open(f"{OUT}/kernel_inputs.json", "w"), indent=2)
for arm in ("control", "ul"):
    subprocess.run([sys.executable, f"{REPO}/scripts/run_exp005.py", "train", "--arm", arm, "--work", OUT,
                    "--train", train, "--ckpt", ckpt, "--device", "cuda"], check=True)
print("EXP005 TRAINING DONE", flush=True)
