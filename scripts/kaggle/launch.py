"""One fixed Kaggle cell for every run: it clones the `kaggle/next` branch and runs this file, which reads
scripts/kaggle/next.json ({"commit": <sha>, "kernel": <path in the repo>}), prints both, and runs that kernel with
@@COMMIT@@ set to the pinned commit. The kernel itself clones the repo again at that commit, so every run stays
pinned and the log names its commit. Cell:

    !git clone -q -b kaggle/next https://github.com/mr-cri-spy/shnu-llm.git /kaggle/temp/next && python /kaggle/temp/next/scripts/kaggle/launch.py
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
nxt = json.load(open(os.path.join(HERE, "next.json")))
commit, kernel = nxt["commit"], nxt["kernel"]
if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"scripts/kaggle/[a-z0-9_]+\.py", kernel):
    sys.exit(f"bad next.json: {nxt}")
src = "/kaggle/temp/pinned"
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", src], check=True)
subprocess.run(["git", "-C", src, "checkout", "-q", commit], check=True)
body = open(os.path.join(src, kernel)).read().replace("@@COMMIT@@", commit)
for k, v in (nxt.get("subst") or {}).items():
    body = body.replace(k, v)
out = "/kaggle/temp/" + os.path.basename(kernel)
open(out, "w").write(body)
print("LAUNCH", kernel, "at", commit, flush=True)
sys.exit(subprocess.run([sys.executable, out]).returncode)
