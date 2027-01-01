"""Kaggle T4 kernel: EXP-030 APIGen hand-off, half (docs/experiments/EXP-030.md; EXP-022 code, configs/exp030.json). Retrains
EXP-023's fine-tune of SHNU GPT from exp016_sft.pt with 15,000 APIGen single-call rows and 2,500 hand-off rows made from them added to train, then
evaluates it with EXP-026's decoding (guided calls, copied values, prefix cache).

Inputs (found by walking /kaggle/input): `exp016_sft.pt` (output of the `shnu gpt` notebook, only read), the
tokenizer (`shnu_bpe.json` with the registered sha256) and the FineWeb-Edu shards (val BPB). Needs internet:
clones the repo, fetches the BFCL v4 files at the registered gorilla commit and the SFT sources (oasst1, dolly,
glaive, ToolACE, APIGen) from the Hub. Runs the tests first and stops before any GPU work if they fail; stops
before training if the data build fails its ToolACE, APIGen or leakage checks.
Output: /kaggle/working/exp030/{exp030_result.json, exp030_cases.jsonl, exp030_handoff.pt}
and /kaggle/working/sft_exp030/stats.json.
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
OUT = "/kaggle/working/exp030"
DATA = "/kaggle/working/sft_exp030"

subprocess.run(["nvidia-smi", "-L"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp030.json"))
# Only the build and the run read configs/exp030.json; the tests must see no override (EXP-022 tests use exp022.json).
TEST_ENV = {k: v for k, v in os.environ.items() if k != "SHNU_EXP_CONFIG"}
RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp030.json")
B = json.load(open(f"{REPO}/configs/exp021.json"))["data"]["bfcl"]

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_exp030.py", f"{REPO}/tests/test_exp029.py", f"{REPO}/tests/test_exp028.py", f"{REPO}/tests/test_exp027.py", f"{REPO}/tests/test_guided_name_mean.py", f"{REPO}/tests/test_exp026.py", f"{REPO}/tests/test_exp025.py", f"{REPO}/tests/test_exp024.py", f"{REPO}/tests/test_exp023.py", f"{REPO}/tests/test_exp022.py",
                         f"{REPO}/tests/test_exp021.py", f"{REPO}/tests/test_exp018.py",
                         f"{REPO}/tests/test_exp016.py"], cwd=REPO, env=TEST_ENV).returncode
    if rc:
        print(f"EXP-030 tests failed (rc={rc}); no GPU time spent", flush=True)
        sys.exit(rc)

subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", B["repo"], GORILLA], check=True)
subprocess.run(["git", "-C", GORILLA, "checkout", "-q", B["commit"], "--", B["dir"]], check=True)
BFCL = os.path.join(GORILLA, B["dir"])
bad = [f for f, h in B["files"].items()
       if hashlib.sha256(open(os.path.join(BFCL, f), "rb").read()).hexdigest() != h]
if bad:
    print(f"BFCL files do not match the registered sha256: {bad}", flush=True)
    sys.exit(3)

ckpt = tokenizer = fineweb = None
toks = []
for d, _, fs in os.walk("/kaggle/input"):
    if "exp016_sft.pt" in fs:
        ckpt = ckpt or os.path.join(d, "exp016_sft.pt")
    if "manifest.json" in fs and any(f.startswith("val_") for f in fs):
        fineweb = fineweb or d
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
for t in sorted(toks):
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]:
        tokenizer = t
        break
missing = [n for n, v in (("exp016_sft.pt", ckpt), ("tokenizer", tokenizer), ("fineweb shards", fineweb)) if v is None]
if missing:
    print(f"inputs not found under /kaggle/input: {missing} (tokenizers seen: {toks})", flush=True)
    sys.exit(2)
print("sft:", ckpt, "| training EXP-030 | tokenizer:", tokenizer,
      "| fineweb:", fineweb, flush=True)

rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp022.py", "--tokenizer", tokenizer,
                     "--bfcl", BFCL, "--out", DATA], cwd=REPO, env=RUN_ENV).returncode
if rc:
    print(f"EXP-030 data build stopped (rc={rc}); no GPU time spent on training", flush=True)
    sys.exit(rc)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/run_exp022.py", "--sft-ckpt", ckpt, "--tokenizer", tokenizer,
                     "--sft", DATA, "--bfcl", BFCL, "--fineweb", fineweb, "--out", OUT],
                    cwd=REPO, env=RUN_ENV).returncode
for f in os.listdir(DATA):          # keep dataset text and downloads out of the saved output; stats.json stays
    if f != "stats.json":
        p = os.path.join(DATA, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("EXP030 DONE rc=", rc, flush=True)
sys.exit(rc)
