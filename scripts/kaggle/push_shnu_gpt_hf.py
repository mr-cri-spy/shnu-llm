"""Kaggle kernel: package SHNU GPT (EXP-016 weights) and upload it to a private Hugging Face repo.

Inputs (found by walking /kaggle/input): `exp016_sft.pt` from the `shnu gpt` notebook and the tokenizer
(`shnu_bpe.json` with the registered sha256). Needs internet and a Kaggle secret named HF_TOKEN holding a
Hugging Face token with write access to REPO. The checkpoint is only read.

Steps: clone the repo at COMMIT, run the export tests, export to safetensors with scripts/export_hf.py
(round-trip logits must match exactly), add the model card as README.md, upload the folder, then download
it again and verify it against export_manifest.json.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO_ID = "Kirancrispy/shnu-gpt"
EXP016_SHA = ""     # not pinned here: export_hf.py records the checkpoint sha256 in export_manifest.json
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/shnu_gpt_export"

os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
TOK_SHA = json.load(open(f"{REPO}/configs/exp016.json"))["data"]["tokenizer_sha256"]

rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_export_hf.py",
                     f"{REPO}/tests/test_load_export.py", f"{REPO}/tests/test_hf_package.py"], cwd=REPO).returncode
if rc:
    print(f"packaging tests failed (rc={rc}); nothing uploaded", flush=True)
    sys.exit(rc)

ckpt, toks = None, []
for d, _, fs in os.walk("/kaggle/input"):
    if "exp016_sft.pt" in fs:
        ckpt = ckpt or os.path.join(d, "exp016_sft.pt")
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
tokenizer = next((t for t in sorted(toks) if hashlib.sha256(open(t, "rb").read()).hexdigest() == TOK_SHA), None)
if not ckpt or not tokenizer:
    print(f"inputs not found: exp016_sft.pt={ckpt} tokenizer={tokenizer} (seen {toks})", flush=True)
    sys.exit(2)

cmd = [sys.executable, f"{REPO}/scripts/export_hf.py", "--ckpt", ckpt, "--tokenizer", tokenizer, "--out", OUT,
       "--config-from-ckpt", "--version", "shnu-gpt-exp016", "--expect-tokenizer-sha", TOK_SHA]
if EXP016_SHA:
    cmd += ["--expect-ckpt-sha", EXP016_SHA]
rc = subprocess.run(cmd, cwd=REPO).returncode
if rc:
    print(f"export failed (rc={rc}); nothing uploaded", flush=True)
    sys.exit(rc)
shutil.copyfile(f"{REPO}/docs/MODEL_CARD_SHNU_GPT.md", os.path.join(OUT, "README.md"))

from kaggle_secrets import UserSecretsClient          # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

token = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=token)
api.create_repo(REPO_ID, repo_type="model", private=True, exist_ok=True)
if not api.repo_info(REPO_ID).private:
    print(f"{REPO_ID} is not private; refusing to upload", flush=True)
    sys.exit(4)
info = api.upload_folder(repo_id=REPO_ID, folder_path=OUT, repo_type="model",
                         commit_message=f"SHNU GPT from EXP-016 (shnu-llm {COMMIT[:7]})")
rev = info.oid if hasattr(info, "oid") else str(info)
print("uploaded commit", rev, flush=True)

sys.path.insert(0, f"{REPO}/src")
from shnu_llm.inference import load_export  # noqa: E402
got = snapshot_download(REPO_ID, revision=rev, token=token)
model, tok, cfg, man = load_export(got)
print("PUSH DONE", json.dumps({"repo": REPO_ID, "revision": rev, "n_params": man.get("n_params"),
                                "outputs": man.get("outputs"), "inputs": man.get("inputs")}), flush=True)
