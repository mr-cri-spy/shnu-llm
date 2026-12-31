"""Kaggle T4 kernel: EXP-036: EXP-034 on the whole train split, with diagnostics (docs/experiments/EXP-036.md, configs/exp036.json). Trains
a LoRA adapter for Qwen2.5-0.5B-Instruct on the EXP-030 train mix and scores the merged model on the EXP-031 gate cases.

Inputs (found by walking /kaggle/input): the SHNU tokenizer (`shnu_bpe.json` with the registered sha256), used
so the EXP-030 data build makes the same train and val split. Needs internet: clones the repo, fetches the BFCL v4
files at the registered gorilla commit, the SFT sources (for the EXP-030 split) and the open model from the
Hub. Runs the tests first and stops before any GPU work if they fail.
Output: /kaggle/working/exp036/{exp036_result.json, exp036_cases.jsonl, adapter/exp036_lora.pt} and /kaggle/working/sft_exp030/stats.json.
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
OUT = "/kaggle/working/exp036"
DATA = "/kaggle/working/sft_exp030"

subprocess.run(["nvidia-smi", "-L"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp030.json"))   # the data build: same val cases as EXP-030
# The build reads configs/exp030.json (and run_exp031 imports the EXP-030 judge with it); the tests must see no override (EXP-022 tests use exp022.json).
TEST_ENV = {k: v for k, v in os.environ.items() if k != "SHNU_EXP_CONFIG"}
RUN_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp030.json", SHNU_OPEN_CONFIG="configs/exp036.json")
B = json.load(open(f"{REPO}/configs/exp021.json"))["data"]["bfcl"]

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_exp036.py", f"{REPO}/tests/test_exp035.py", f"{REPO}/tests/test_exp034.py", f"{REPO}/tests/test_exp033.py", f"{REPO}/tests/test_exp032.py", f"{REPO}/tests/test_lora.py", f"{REPO}/tests/test_exp031.py", f"{REPO}/tests/test_open_model.py", f"{REPO}/tests/test_exp030.py", f"{REPO}/tests/test_exp029.py", f"{REPO}/tests/test_exp028.py", f"{REPO}/tests/test_exp027.py", f"{REPO}/tests/test_guided_name_mean.py", f"{REPO}/tests/test_exp026.py", f"{REPO}/tests/test_exp025.py", f"{REPO}/tests/test_exp024.py", f"{REPO}/tests/test_exp023.py", f"{REPO}/tests/test_exp022.py",
                         f"{REPO}/tests/test_exp021.py", f"{REPO}/tests/test_exp018.py",
                         f"{REPO}/tests/test_exp016.py"], cwd=REPO, env=TEST_ENV).returncode
    if rc:
        print(f"EXP-036 tests failed (rc={rc}); no GPU time spent", flush=True)
        sys.exit(rc)

subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", B["repo"], GORILLA], check=True)
subprocess.run(["git", "-C", GORILLA, "checkout", "-q", B["commit"], "--", B["dir"]], check=True)
BFCL = os.path.join(GORILLA, B["dir"])
bad = [f for f, h in B["files"].items()
       if hashlib.sha256(open(os.path.join(BFCL, f), "rb").read()).hexdigest() != h]
if bad:
    print(f"BFCL files do not match the registered sha256: {bad}", flush=True)
    sys.exit(3)

tokenizer = None
toks = []
for d, _, fs in os.walk("/kaggle/input"):
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
for t in sorted(toks):
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]:
        tokenizer = t
        break
if tokenizer is None:
    print(f"tokenizer not found under /kaggle/input (seen: {toks})", flush=True)
    sys.exit(2)
print("EXP-036 LoRA, whole train split, near hand-offs | tokenizer:", tokenizer, flush=True)

BUILD_ENV = dict(TEST_ENV, SHNU_EXP_CONFIG="configs/exp036_data.json")   # near-topic hand-off fills, no promise-only glaive chats; train only
rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp022.py", "--tokenizer", tokenizer,
                     "--bfcl", BFCL, "--out", DATA], cwd=REPO, env=BUILD_ENV).returncode
if rc:
    print(f"EXP-036 data build stopped (rc={rc}); no GPU time spent", flush=True)
    sys.exit(rc)
ST = json.load(open(os.path.join(DATA, "stats.json")))
near = ST["augment_train"].get("fill_near", 0) + ST.get("augment_train_apigen", {}).get("fill_near", 0)
print("near-topic hand-off fills:", near, "| random:", ST["augment_train"].get("fill_random", 0)
      + ST.get("augment_train_apigen", {}).get("fill_random", 0), "| val fills:", ST["augment_val"].get("fill_near", 0), flush=True)
promised = ST["sources"]["glaive_train"].get("promise_endings_dropped", 0)
print("glaive train chats ending on a promise, dropped:", promised, flush=True)
if promised < 500:
    print("too few promise-only chats found: the filter did not run as registered; stop; no GPU time spent", flush=True)
    sys.exit(9)
if near < 500 or ST["augment_val"].get("fill_near", 0):
    print("too few near-topic fills, or val changed: stop; no GPU time spent", flush=True)
    sys.exit(8)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/run_exp032.py", "--sft", DATA, "--bfcl", BFCL, "--out", OUT],
                    cwd=REPO, env=RUN_ENV).returncode
for f in os.listdir(DATA):          # keep dataset text and downloads out of the saved output; stats.json stays
    if f != "stats.json":
        p = os.path.join(DATA, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
print("EXP036 DONE rc=", rc, flush=True)
sys.exit(rc)
