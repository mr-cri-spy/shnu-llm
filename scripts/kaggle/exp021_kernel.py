"""Kaggle T4 kernel: EXP-021 Gatekeeper on SHNU GPT (docs/experiments/EXP-021.md). No training.

Inputs (found by walking /kaggle/input): `exp016_sft.pt` (output of the `shnu gpt` notebook) and the
tokenizer (`shnu_bpe.json` with the registered sha256). Needs internet: clones the repo, fetches the BFCL v4
data files at the registered gorilla commit, and rebuilds the EXP-016 val split from the Hub. Runs
tests/test_exp021.py first and stops before any GPU work if they fail.
Output: /kaggle/working/exp021/exp021_result.json and exp021_cases.jsonl.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
GORILLA = "/kaggle/temp/gorilla"
OUT = "/kaggle/working/exp021"
DATA = "/kaggle/working/sft_exp016"

subprocess.run(["nvidia-smi", "-L"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp021.json"))
TOK_SHA = json.load(open(f"{REPO}/configs/exp016.json"))["data"]["tokenizer_sha256"]

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_exp021.py",
                         f"{REPO}/tests/test_exp018.py", f"{REPO}/tests/test_exp016.py"], cwd=REPO).returncode
    if rc:
        print(f"EXP-021 tests failed (rc={rc}); no GPU time spent", flush=True)
        sys.exit(rc)

b = EXP["data"]["bfcl"]
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", b["repo"], GORILLA], check=True)
subprocess.run(["git", "-C", GORILLA, "checkout", "-q", b["commit"], "--", b["dir"]], check=True)
BFCL = os.path.join(GORILLA, b["dir"])
bad = [f for f, h in b["files"].items()
       if hashlib.sha256(open(os.path.join(BFCL, f), "rb").read()).hexdigest() != h]
if bad:
    print(f"BFCL files do not match the registered sha256: {bad}", flush=True)
    sys.exit(3)

ckpt = tokenizer = None
toks = []
for d, _, fs in os.walk("/kaggle/input"):
    if "exp016_sft.pt" in fs:
        ckpt = ckpt or os.path.join(d, "exp016_sft.pt")
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
for t in sorted(toks):
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == TOK_SHA:
        tokenizer = t
        break
missing = [n for n, v in (("exp016_sft.pt", ckpt), ("tokenizer", tokenizer)) if v is None]
if missing:
    print(f"inputs not found under /kaggle/input: {missing} (tokenizers seen: {toks})", flush=True)
    sys.exit(2)
print("sft:", ckpt, "| tokenizer:", tokenizer, flush=True)

rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp016.py", "--tokenizer", tokenizer, "--out", DATA],
                    cwd=REPO).returncode
if rc:
    print(f"val set rebuild failed (rc={rc})", flush=True)
    sys.exit(rc)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/run_exp021.py", "--sft-ckpt", ckpt, "--tokenizer", tokenizer,
                     "--sft", DATA, "--bfcl", BFCL, "--out", OUT], cwd=REPO).returncode
for f in os.listdir(DATA):
    if f != "stats.json":
        p = os.path.join(DATA, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("EXP021 DONE rc=", rc, flush=True)
sys.exit(rc)
