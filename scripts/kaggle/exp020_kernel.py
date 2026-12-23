"""Kaggle T4 kernel: EXP-020 repetition-focused DPO of a copy of SHNU GPT (docs/experiments/EXP-020.md).

Inputs (found by walking /kaggle/input): `exp016_sft.pt` (output of the `shnu gpt` notebook), the tokenizer
(`shnu_bpe.json` with the registered sha256) and the FineWeb-Edu shards (val BPB). Needs internet: clones the
repo and downloads the SFT and preference datasets from the Hub. Runs the tests first and stops before any GPU
work if they fail. Output: /kaggle/working/exp020/{exp020_dpo.pt, exp020_result.json} plus data stats.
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
OUT = "/kaggle/working/exp020"
SFT = "/kaggle/working/sft_exp016"
DPO = "/kaggle/working/dpo_exp019"

subprocess.run(["nvidia-smi", "-L"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
TOK_SHA = json.load(open(f"{REPO}/configs/exp016.json"))["data"]["tokenizer_sha256"]

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q"] +
                        [f"{REPO}/tests/{t}" for t in ("test_exp020.py", "test_exp019.py", "test_exp018.py", "test_exp016.py",
                                                      "test_server.py", "test_server_chat.py")],
                        cwd=REPO).returncode
    if rc:
        print(f"EXP-020 tests failed (rc={rc}); no GPU time spent", flush=True)
        sys.exit(rc)

ckpt = tokenizer = fineweb = None
toks = []
for d, _, fs in os.walk("/kaggle/input"):
    if "exp016_sft.pt" in fs:
        ckpt = ckpt or os.path.join(d, "exp016_sft.pt")
    if "manifest.json" in fs and any(f.startswith("val_") for f in fs):
        fineweb = d
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
for t in sorted(toks):
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == TOK_SHA:
        tokenizer = t
        break
missing = [n for n, v in (("exp016_sft.pt", ckpt), ("tokenizer", tokenizer), ("fineweb shards", fineweb)) if v is None]
if missing:
    print(f"inputs not found under /kaggle/input: {missing} (tokenizers seen: {toks})", flush=True)
    sys.exit(2)
print("sft:", ckpt, "| tokenizer:", tokenizer, "| fineweb:", fineweb, flush=True)

for cmd in ([f"{REPO}/scripts/prepare_sft_exp016.py", "--tokenizer", tokenizer, "--out", SFT],
            [f"{REPO}/scripts/prepare_dpo_exp019.py", "--tokenizer", tokenizer, "--out", DPO, "--train", "1000"]):
    rc = subprocess.run([sys.executable] + cmd, cwd=REPO).returncode
    if rc:
        print(f"data build failed (rc={rc}): {cmd[0]}", flush=True)
        sys.exit(rc)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/run_exp019.py", "--sft-ckpt", ckpt, "--tokenizer", tokenizer,
                     "--sft", SFT, "--dpo", DPO, "--fineweb", fineweb, "--out", OUT, "--config", "configs/exp020.json"], cwd=REPO).returncode
for d, keep in ((SFT, ("stats.json",)), (DPO, ("uf_stats.json",))):
    for f in os.listdir(d):
        if f not in keep:
            p = os.path.join(d, f)
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("EXP020 DONE rc=", rc, flush=True)
sys.exit(rc)
