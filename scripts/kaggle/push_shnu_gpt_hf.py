"""Kaggle kernel: package SHNU GPT (EXP-016 weights) and upload it to a private Hugging Face repo.

Inputs (found by walking /kaggle/input): `exp016_sft.pt` from the `shnu gpt` notebook and the tokenizer
(`shnu_bpe.json` with the registered sha256). Needs internet and a Kaggle secret named HF_TOKEN holding a
Hugging Face token with write access to REPO. The checkpoint is only read.

Steps: clone the repo at COMMIT, run the export tests, export to safetensors with scripts/export_hf.py
(round-trip logits must match exactly), add the model card as README.md, upload the folder, then download
it again and verify it against export_manifest.json, then serve it from the Hub with `shnu serve --hf-repo`
and check /chat end to end: one tool request must return a parsed tool call, one plain request must return
text and no call. Prints PUSH DONE, then SERVE OK (exit 5 if the served checks fail).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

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

# End to end: serve the uploaded revision from the Hub and call /chat as a client would.
env = dict(os.environ, HF_TOKEN=token, PYTHONPATH=f"{REPO}/src")
srv = subprocess.Popen([sys.executable, "-m", "shnu_llm.cli", "serve", "--hf-repo", REPO_ID, "--hf-revision", rev,
                        "--port", "8765", "--label", "shnu-gpt"], cwd=REPO, env=env)


def post(path, body, timeout=120):
    req = urllib.request.Request(f"http://127.0.0.1:8765{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


try:
    for _ in range(120):
        try:
            health = json.loads(urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=5).read())
            break
        except Exception:
            if srv.poll() is not None:
                print(f"server exited early (rc={srv.returncode})", flush=True)
                sys.exit(5)
            time.sleep(2)
    else:
        print("server did not come up in 240 s", flush=True)
        sys.exit(5)
    tools = [{"name": "get_weather", "description": "Current weather for a city.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
    tool_r = post("/chat", {"messages": [{"role": "user", "content": "What is the weather in Mysore right now?"}],
                            "tools": tools, "max_new_tokens": 64})
    chat_r = post("/chat", {"messages": [{"role": "user", "content": "Give me one tip for a good morning routine."}],
                            "max_new_tokens": 64})
    ok = bool(tool_r.get("tool_call") and tool_r["tool_call"].get("name") == "get_weather"
              and chat_r.get("tool_call") is None and (chat_r.get("message") or {}).get("content", "").strip())
    print("SERVE", json.dumps({"health": health, "tool": tool_r, "chat": chat_r}), flush=True)
    if not ok:
        print("served /chat checks failed", flush=True)
        sys.exit(5)
    print("SERVE OK", json.dumps({"repo": REPO_ID, "revision": rev}), flush=True)
finally:
    srv.terminate()
