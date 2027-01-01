"""Kaggle T4 kernel: end-to-end /chat launch check (scripts/e2e_chat.py). Not an experiment: no training.

SHNU 125M (exp016_sft.pt) writes the words; the open tool-call model (Qwen2.5-0.5B-Instruct at the pinned
revision, plus the LoRA adapter file from an EXP-032-style run) decides calls and hand-offs. The real HTTP server
runs on localhost and gets held-out cases from the EXP-030 val split over HTTP.

Inputs (found by walking /kaggle/input, then /kaggle/working): `exp016_sft.pt`, the SHNU tokenizer
(`shnu_bpe.json` with the registered sha256) and the adapter file named in ADAPTER, which a training run earlier in
the same session may have just written (scripts/kaggle/launch.py steps). Clones the repo twice: DATA_COMMIT builds the
EXP-030 split; ROUTER_COMMIT holds the server and this check.
Output: /kaggle/working/e2e/{e2e_result.json, e2e_cases.jsonl}.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROUTER_COMMIT = "@@ROUTER@@"
DATA_COMMIT = "@@DATA@@"
ADAPTER = "@@ADAPTER@@"                 # e.g. exp033_lora.pt
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
R, D = "/kaggle/temp/router", "/kaggle/temp/data"
OUT, SFT = "/kaggle/working/e2e", "/kaggle/temp/sft_exp030"

if shutil.which("nvidia-smi"):
    subprocess.run(["nvidia-smi", "-L"], check=False)
for path, commit in ((R, ROUTER_COMMIT), (D, DATA_COMMIT)):
    subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", path], check=True)
    subprocess.run(["git", "-C", path, "checkout", "-q", commit], check=True)
rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{R}/tests/test_e2e_chat.py", f"{R}/tests/test_tool_caller_load.py",
                     f"{R}/tests/test_server_chat.py", f"{R}/tests/test_open_model.py", f"{R}/tests/test_lora.py"],
                    cwd=R).returncode
if rc:
    print(f"e2e tests failed (rc={rc}); no GPU time spent", flush=True)
    sys.exit(rc)

EXP = json.load(open(f"{D}/configs/exp030.json"))
B = json.load(open(f"{D}/configs/exp021.json"))["data"]["bfcl"]
found = {"ckpt": None, "tok": [], "adapter": None}
for d, _, fs in [w for root in ("/kaggle/input", "/kaggle/working") for w in os.walk(root)]:
    if "exp016_sft.pt" in fs and not found["ckpt"]:
        found["ckpt"] = os.path.join(d, "exp016_sft.pt")
    if "shnu_bpe.json" in fs:
        found["tok"].append(os.path.join(d, "shnu_bpe.json"))
    if ADAPTER in fs and not found["adapter"]:
        found["adapter"] = os.path.join(d, ADAPTER)
tok = next((t for t in sorted(found["tok"])
            if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["data"]["tokenizer_sha256"]), None)
if not (found["ckpt"] and tok and found["adapter"]):
    print("inputs missing:", {k: v for k, v in found.items()}, "tokenizer ok:", bool(tok), flush=True)
    sys.exit(2)
print("e2e inputs:", found["ckpt"], tok, found["adapter"], flush=True)

import torch  # noqa: E402
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"       # CPU when the notebook has no GPU (slower)
print("tool model device:", DEVICE, flush=True)
G = "/kaggle/temp/gorilla_e2e"     # its own folder: a training step before it may have cloned /kaggle/temp/gorilla
shutil.rmtree(G, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", B["repo"], G], check=True)
subprocess.run(["git", "-C", G, "checkout", "-q", B["commit"], "--", B["dir"]], check=True)
env = dict(os.environ, SHNU_EXP_CONFIG="configs/exp030.json")
rc = subprocess.run([sys.executable, f"{D}/scripts/prepare_sft_exp022.py", "--tokenizer", tok,
                     "--bfcl", os.path.join(G, B["dir"]), "--out", SFT], cwd=D, env=env).returncode
if rc:
    print(f"EXP-030 data build stopped (rc={rc})", flush=True)
    sys.exit(rc)
rc = subprocess.run([sys.executable, f"{R}/scripts/e2e_chat.py", "--sft-ckpt", found["ckpt"], "--tokenizer", tok,
                     "--tool-model", "Qwen/Qwen2.5-0.5B-Instruct", "--tool-revision", QWEN_REVISION,
                     "--tool-adapter", found["adapter"], "--tool-device", DEVICE, "--sft", SFT, "--out", OUT],
                    cwd=R).returncode
shutil.rmtree(SFT, ignore_errors=True)
print("E2E DONE rc=", rc, flush=True)
sys.exit(rc)
