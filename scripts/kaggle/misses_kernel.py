"""Kaggle CPU kernel: why held-out tool calls miss (scripts/analyze_misses.py). No GPU, no training.

Run from a clone of the repo: python <repo>/scripts/kaggle/misses_kernel.py
Inputs (found by walking /kaggle/input): a finished run's exp03*_cases.jsonl (the notebook output of
kirancrispy/shnu-gpt-decoding) and the SHNU tokenizer `shnu_bpe.json` with the registered sha256, so the EXP-030
data build makes the same val split. Needs internet for the SFT sources and the BFCL files.
Output: the report in the log (MISS_TYPE / NOCALL_TYPE / REFCHECK lines) and /kaggle/working/misses/<run>.json.
Then, if the run's adapter is also an input (exp035_lora.pt), the promise guard (scripts/guard_eval.py) on CPU:
GUARD_BEFORE / GUARD_AFTER lines and /kaggle/working/guard/.
"""
import hashlib
import json
import os
import subprocess
import sys

# This branch's CPU notebook (kirancrispy/notebookbed1d2ae50) runs this file from a fixed cell. When the branch
# carries scripts/kaggle/next.json, the notebook runs those pinned steps instead (scripts/kaggle/launch.py), so a
# new CPU job needs no change to the cell.
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(_HERE, "next.json")):
    sys.exit(subprocess.run([sys.executable, os.path.join(_HERE, "launch.py")]).returncode)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GORILLA = "/kaggle/temp/gorilla"
DATA = "/kaggle/temp/sft_exp030"
OUT = "/kaggle/working/misses"
EXP = json.load(open(f"{REPO}/configs/exp030.json"))
B = json.load(open(f"{REPO}/configs/exp021.json"))["data"]["bfcl"]
ENV = {k: v for k, v in os.environ.items() if k != "SHNU_EXP_CONFIG"}

cases, toks = [], []
for d, _, fs in os.walk("/kaggle/input"):
    for f in fs:
        if f == "shnu_bpe.json":
            toks.append(os.path.join(d, f))
        if f.startswith("exp03") and f.endswith("_cases.jsonl"):
            cases.append(os.path.join(d, f))
tokenizer = next((t for t in sorted(toks)
                  if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]), None)
print("cases files:", cases, "| tokenizer:", tokenizer, flush=True)
if not cases or tokenizer is None:
    print("missing input: need a run's cases file and the SHNU tokenizer", flush=True)
    sys.exit(2)

subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", B["repo"], GORILLA], check=True)
subprocess.run(["git", "-C", GORILLA, "checkout", "-q", B["commit"], "--", B["dir"]], check=True)
rc = subprocess.run([sys.executable, f"{REPO}/scripts/prepare_sft_exp022.py", "--tokenizer", tokenizer,
                     "--bfcl", os.path.join(GORILLA, B["dir"]), "--out", DATA], cwd=REPO,
                    env=dict(ENV, SHNU_EXP_CONFIG="configs/exp036_data.json")).returncode   # val as exp034/exp030; also checks the EXP-036 filter
if rc:
    print(f"data build stopped (rc={rc})", flush=True)
    sys.exit(rc)
ST = json.load(open(os.path.join(DATA, "stats.json")))
print("BUILDCHECK", json.dumps({"promise_endings_dropped": ST.get("promise_endings_dropped"),
                                "glaive_train": ST["sources"]["glaive_train"].get("kept"), "train": ST["train"]["n"],
                                "val": ST["val"]["n"], "val_fills": ST["augment_val"].get("fill_near", 0)}), flush=True)
os.makedirs(OUT, exist_ok=True)
for c in sorted(cases):
    run = os.path.basename(c).split("_")[0]
    print(f"===== {run} ({c})", flush=True)
    subprocess.run([sys.executable, f"{REPO}/scripts/analyze_misses.py", "--val", os.path.join(DATA, "val.jsonl"),
                    "--cases", c, "--out", os.path.join(OUT, f"{run}.json")], cwd=REPO,
                   env=dict(ENV, SHNU_EXP_CONFIG="configs/exp030.json"), check=False)
print("MISSES DONE", flush=True)
adapters = [os.path.join(d, f) for d, _, fs in os.walk("/kaggle/input") for f in fs if f == "exp035_lora.pt"]
c35 = [c for c in cases if os.path.basename(c) == "exp035_cases.jsonl"]
if adapters and c35:
    rc = subprocess.run([sys.executable, f"{REPO}/scripts/guard_eval.py", "--sft", DATA, "--bfcl",
                         os.path.join(GORILLA, B["dir"]), "--cases", c35[0], "--adapter", adapters[0],
                         "--out", "/kaggle/working/guard", "--device", "cpu"], cwd=REPO,
                        env=dict(ENV, SHNU_EXP_CONFIG="configs/exp030.json")).returncode
    print("GUARD DONE rc=", rc, flush=True)
