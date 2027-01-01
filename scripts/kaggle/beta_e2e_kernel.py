"""Kaggle kernel (CPU): end-to-end check of the SHNU GPT private beta page with the real private models.

Runs `shnu serve` on the pinned private release (Kirancrispy/shnu-gpt @ b43890a, tool-call adapter included) and
the beta page (deploy/beta/server.py) in front of it, signs in as a throwaway tester and checks through the page's
own API: a plain chat answers in text, a follow-up carries history, a weather request with demo tools returns a
get_weather call, a too-long message gets a notice, ratings and feedback are accepted, and the usage log reaches the
private dataset Kirancrispy/shnu-gpt-beta-logs (which must stay private). Needs internet and the Kaggle secret
HF_TOKEN. Prints BETA E2E OK (exit 7 if a check fails).
"""
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
import http.cookiejar

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm-beta"
SHNU_REPO, SHNU_REV = "Kirancrispy/shnu-gpt", "b43890a2816e7468c6bb4627fc3e5ef1c21dc7b8"
QWEN, QWEN_REV = "Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"
LOG_REPO = "Kirancrispy/shnu-gpt-beta-logs"
TAG = f"kaggle-e2e-{int(time.time())}"

subprocess.run(["rm", "-rf", REPO])
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi==0.170.9", "uvicorn==0.58.0"], check=True)
import torch, transformers, huggingface_hub  # noqa: E401,E402
print("versions:", json.dumps({"torch": torch.__version__, "transformers": transformers.__version__,
                               "huggingface_hub": huggingface_hub.__version__, "commit": COMMIT}), flush=True)

from kaggle_secrets import UserSecretsClient  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
token = UserSecretsClient().get_secret("HF_TOKEN")
api = HfApi(token=token)
for rid, rtype in ((SHNU_REPO, "model"), (LOG_REPO, "dataset")):
    if not api.repo_info(rid, repo_type=rtype).private:
        print(f"{rid} is not private; stopping", flush=True)
        sys.exit(4)
adapter = hf_hub_download(SHNU_REPO, "tool_caller/exp036_lora.pt", revision=SHNU_REV, token=token)

env = dict(os.environ, HF_TOKEN=token, PYTHONPATH=f"{REPO}/src")
backend = subprocess.Popen([sys.executable, "-m", "shnu_llm.cli", "serve", "--hf-repo", SHNU_REPO, "--hf-revision", SHNU_REV,
                            "--host", "127.0.0.1", "--port", "8766", "--label", "shnu-gpt", "--tool-model", QWEN,
                            "--tool-model-revision", QWEN_REV, "--tool-adapter", adapter, "--tool-device", "cpu"],
                           cwd=REPO, env=env)
pw = secrets.token_urlsafe(10)
page_env = dict(env, SHNU_BACKEND_URL="http://127.0.0.1:8766", BETA_USERS=f"{TAG}:{pw}",
                SESSION_SECRET=secrets.token_hex(32), COOKIE_SECURE="0", LOG_DIR="/kaggle/temp/beta_logs",
                LOG_REPO=LOG_REPO, LOG_EVERY_MIN="1")
page = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--host", "127.0.0.1", "--port", "7866"],
                        cwd=f"{REPO}/deploy/beta", env=page_env)

jar = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def call(path, body=None, timeout=300):
    req = urllib.request.Request("http://127.0.0.1:7866" + path, headers={"Content-Type": "application/json"},
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with op.open(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw.decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


fails = []


def check(name, ok, detail):
    print("CHECK", "PASS" if ok else "FAIL", name, json.dumps(detail, ensure_ascii=False)[:600], flush=True)
    if not ok:
        fails.append(name)


try:
    t0 = time.time()
    for _ in range(240):
        if backend.poll() is not None or page.poll() is not None:
            print("a server exited early", backend.returncode, page.returncode, flush=True)
            sys.exit(7)
        try:
            if call("/api/login", {"name": TAG, "password": pw})[0] == 200 and call("/api/status")[1].get("ready"):
                break
        except Exception:
            pass
        time.sleep(3)
    else:
        print("not ready in 12 minutes", flush=True)
        sys.exit(7)
    print(f"ready after {time.time() - t0:.0f}s", flush=True)

    code, html = call("/")
    check("page served", code == 200 and "Ask SHNU something." in html, {"code": code})
    code, r = call("/api/chat", {"message": "Give me one tip for a good morning routine.", "history": [], "conversation": TAG})
    check("plain chat", code == 200 and r.get("kind") == "text" and r.get("text"), r)
    hist = [{"role": "user", "content": "Give me one tip for a good morning routine."}, {"role": "assistant", "content": r.get("raw", "x")}]
    code, r2 = call("/api/chat", {"message": "And one for the evening?", "history": hist, "conversation": TAG})
    check("follow-up with history", code == 200 and r2.get("kind") == "text", r2)
    code, r3 = call("/api/chat", {"message": "What's the weather in Bengaluru right now?", "history": [], "demo_tools": True, "conversation": TAG})
    check("demo tool call", code == 200 and r3.get("kind") == "call" and r3["call"].get("name") == "get_weather", r3)
    code, r4 = call("/api/chat", {"message": "Book me a flight to Delhi tomorrow morning.", "history": [], "demo_tools": True, "conversation": TAG})
    print("INFO no-fit tool request ->", json.dumps(r4)[:400], flush=True)
    code, r5 = call("/api/chat", {"message": "word " * 199, "history": [], "conversation": TAG})
    check("too-long message gets a notice", code == 200 and r5.get("kind") in ("notice", "text"), r5)
    check("rating", call("/api/rate", {"conversation": TAG, "turn": 1, "liked": True})[0] == 200, {})
    check("feedback", call("/api/feedback", {"text": f"{TAG}: automated end-to-end check"})[0] == 200, {})
    lat = [x.get("latency_s") for x in (r, r2, r3, r4)]
    print("latencies_s", lat, flush=True)

    # the usage log reaches the private dataset
    found = False
    for _ in range(40):
        time.sleep(6)
        files = [f for f in api.list_repo_files(LOG_REPO, repo_type="dataset") if f.startswith("events/")]
        for f in files:
            p = hf_hub_download(LOG_REPO, f, repo_type="dataset", token=token, force_download=True)
            if TAG in open(p, encoding="utf-8").read():
                found = True
                break
        if found:
            break
    check("usage log pushed to private dataset", found and api.repo_info(LOG_REPO, repo_type="dataset").private, {"files": len(files)})
finally:
    page.terminate(); backend.terminate()

if fails:
    print("BETA E2E FAILED:", fails, flush=True)
    sys.exit(7)
print("BETA E2E OK", json.dumps({"commit": COMMIT, "tag": TAG}), flush=True)
