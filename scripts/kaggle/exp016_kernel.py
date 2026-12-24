"""Kaggle T4 kernel: EXP-016 general SFT of the frozen 125M base, then its gate eval (docs/experiments/EXP-016.md).

Inputs (found by walking /kaggle/input): the frozen base (`checkpoint_latest.pt` under a path with
`125m-base` or `exp010`), the tokenizer (`shnu_bpe.json` with the registered sha256) and the FineWeb-Edu
shards (val BPB). Needs internet: clones the repo and downloads the SFT datasets from the Hub.
Runs tests/test_exp016.py first and stops before any training if they fail.
Output: /kaggle/working/exp016/{exp016_sft.pt, exp016_result.json}, /kaggle/working/sft_exp016/stats.json.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/exp016"
DATA = "/kaggle/working/sft_exp016"

subprocess.run(["nvidia-smi", "-L"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp016.json"))

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_exp016.py"], cwd=REPO).returncode
    if rc:
        sys.exit(f"EXP-016 tests failed (rc={rc}); no GPU time spent on training")

base = fineweb = tokenizer = None
toks = []
for d, _, fs in os.walk("/kaggle/input"):
    if "checkpoint_latest.pt" in fs and ("125m-base" in d or "exp010" in d):
        base = base or os.path.join(d, "checkpoint_latest.pt")
    if "manifest.json" in fs and any(f.startswith("val_") for f in fs):
        fineweb = d
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
for t in sorted(toks):
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]:
        tokenizer = t
        break
missing = [n for n, v in (("frozen base", base), ("fineweb shards", fineweb), ("tokenizer", tokenizer)) if v is None]
if missing:
    sys.exit(f"inputs not found under /kaggle/input: {missing} (tokenizers seen: {toks})")
print("base:", base, "| fineweb:", fineweb, "| tokenizer:", tokenizer, flush=True)

rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp016.py", "--tokenizer", tokenizer, "--out", DATA],
                    cwd=REPO).returncode
if rc:
    sys.exit(f"SFT data build failed (rc={rc})")
rc = subprocess.run([sys.executable, f"{REPO}/scripts/run_exp016.py", "--base", base, "--tokenizer", tokenizer,
                     "--sft", DATA, "--fineweb", fineweb, "--out", OUT], cwd=REPO).returncode
import shutil
for f in os.listdir(DATA):          # keep dataset text and downloads out of the saved output; stats.json stays
    if f != "stats.json":
        p = os.path.join(DATA, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("EXP016 DONE rc=", rc, flush=True)
sys.exit(rc)
