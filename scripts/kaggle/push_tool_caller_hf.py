"""Kaggle kernel: add the EXP-036 tool-call adapter to the private repo Kirancrispy/shnu-gpt and check /chat
served end to end from the Hub (SHNU 125M weights already there since Dec 26, plus this adapter).

Inputs (walked from /kaggle/input): `exp036_lora.pt` and `exp036_result.json` from the `shnu gpt decoding`
notebook's EXP-036 version (verdict must be PASS). Needs internet and a Kaggle secret HF_TOKEN with write access.
Uploads tool_caller/{exp036_lora.pt, tool_caller.json, exp036_result.json} and the updated model card
(README.md); the SHNU files are left as they are. Then downloads the new revision, checks the adapter sha256 and
the SHNU manifest, serves it with `shnu serve --hf-repo ... --tool-adapter ...` and calls /chat: one tool request
must return a get_weather call, one plain request plain text. Prints PUSH DONE, then SERVE OK (exit 5 if not).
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
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
REPO = "/kaggle/temp/shnu-llm-push"
OUT = "/kaggle/working/shnu_gpt_tool_caller"

shutil.rmtree(REPO, ignore_errors=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_tool_caller_load.py",
                     f"{REPO}/tests/test_open_model.py", f"{REPO}/tests/test_server_chat.py",
                     f"{REPO}/tests/test_lora.py"], cwd=REPO).returncode
if rc:
    print(f"tests failed (rc={rc}); nothing uploaded", flush=True)
    sys.exit(rc)

adapter = result = None
for d, _, fs in os.walk("/kaggle/input"):
    if "exp036_lora.pt" in fs and not adapter:
        adapter = os.path.join(d, "exp036_lora.pt")
    if "exp036_result.json" in fs and not result:
        result = os.path.join(d, "exp036_result.json")
if not adapter or not result:
    print("inputs not found:", adapter, result, flush=True)
    sys.exit(2)
res = json.load(open(result))
verdict = res.get("verdict") or {}
print("inputs:", adapter, result, "verdict:", json.dumps(verdict), flush=True)
if verdict.get("PASS") is not True:
    print("EXP-036 result is not PASS; nothing uploaded", flush=True)
    sys.exit(3)
sha = hashlib.sha256(open(adapter, "rb").read()).hexdigest()

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/tool_caller")
shutil.copyfile(adapter, f"{OUT}/tool_caller/exp036_lora.pt")
shutil.copyfile(result, f"{OUT}/tool_caller/exp036_result.json")
json.dump({"base": QWEN, "base_revision": QWEN_REVISION, "base_license": "Apache-2.0",
           "adapter": "tool_caller/exp036_lora.pt", "adapter_sha256": sha, "experiment": "EXP-036",
           "decoding": {"greedy": True, "repetition_penalty": 1.0, "promise_guard": True},
           "code_commit": COMMIT}, open(f"{OUT}/tool_caller/tool_caller.json", "w"), indent=1)
shutil.copyfile(f"{REPO}/docs/MODEL_CARD_SHNU_GPT.md", f"{OUT}/README.md")

from kaggle_secrets import UserSecretsClient          # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

token = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=token)
if not api.repo_info(REPO_ID).private:
    print(f"{REPO_ID} is not private; refusing to upload", flush=True)
    sys.exit(4)
info = api.upload_folder(repo_id=REPO_ID, folder_path=OUT, repo_type="model",
                         commit_message=f"Add the EXP-036 tool-call adapter (Qwen2.5-0.5B-Instruct LoRA) and model card (shnu-llm {COMMIT[:7]})")
rev = info.oid if hasattr(info, "oid") else str(info)
print("uploaded commit", rev, flush=True)
if not api.repo_info(REPO_ID).private:
    print(f"{REPO_ID} is not private after upload", flush=True)
    sys.exit(4)

sys.path.insert(0, f"{REPO}/src")
from shnu_llm.inference import load_export  # noqa: E402
got = snapshot_download(REPO_ID, revision=rev, token=token)
got_sha = hashlib.sha256(open(f"{got}/tool_caller/exp036_lora.pt", "rb").read()).hexdigest()
model, tok, cfg, man = load_export(got)
files = sorted(os.path.relpath(os.path.join(d, f), got) for d, _, fs in os.walk(got) for f in fs if ".cache" not in d)
print("PUSH DONE", json.dumps({"repo": REPO_ID, "revision": rev, "adapter_sha_ok": got_sha == sha,
                               "shnu_params": man.get("n_params"), "files": files}), flush=True)
if got_sha != sha:
    sys.exit(6)
del model

env = dict(os.environ, HF_TOKEN=token, PYTHONPATH=f"{REPO}/src")
srv = subprocess.Popen([sys.executable, "-m", "shnu_llm.cli", "serve", "--hf-repo", REPO_ID, "--hf-revision", rev,
                        "--port", "8766", "--label", "shnu-gpt", "--tool-model", QWEN,
                        "--tool-model-revision", QWEN_REVISION, "--tool-adapter", f"{got}/tool_caller/exp036_lora.pt",
                        "--tool-device", "cpu"], cwd=REPO, env=env)


def post(path, body, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:8766{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


try:
    for _ in range(180):
        try:
            health = json.loads(urllib.request.urlopen("http://127.0.0.1:8766/health", timeout=5).read())
            break
        except Exception:
            if srv.poll() is not None:
                print(f"server exited early (rc={srv.returncode})", flush=True)
                sys.exit(5)
            time.sleep(2)
    else:
        print("server did not come up in 360 s", flush=True)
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
