"""One fixed Kaggle cell for every run: it clones the `kaggle/next` branch and runs this file, which reads
scripts/kaggle/next.json ({"commit": <sha>, "kernel": <path in the repo>}, or {"steps": [such objects]} run in
order), prints each, and runs that kernel with @@COMMIT@@ set to the pinned commit. A step with
"if_pass": <result json path> runs only when that file's verdict says PASS (e.g. the end-to-end check after a
training run that passed). The kernel itself clones the repo again at that commit, so every run stays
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


def run_step(st, k):
    commit, kernel = st["commit"], st["kernel"]
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not re.fullmatch(r"scripts/kaggle/[a-z0-9_]+\.py", kernel):
        sys.exit(f"bad step: {st}")
    if st.get("if_pass"):
        try:
            ok = json.load(open(st["if_pass"]))["verdict"]["PASS"]
        except Exception as e:
            ok = False
            print("if_pass unreadable:", e, flush=True)
        if not ok:
            print("SKIP", kernel, "(", st["if_pass"], "did not pass )", flush=True)
            return 0
    src = f"/kaggle/temp/pinned{k}"
    if not os.path.isdir(src):
        subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", src], check=True)
    subprocess.run(["git", "-C", src, "checkout", "-q", commit], check=True)
    body = open(os.path.join(src, kernel)).read().replace("@@COMMIT@@", commit)
    for a, b in (st.get("subst") or {}).items():
        body = body.replace(a, b)
    out = "/kaggle/temp/" + os.path.basename(kernel)
    open(out, "w").write(body)
    print("LAUNCH", kernel, "at", commit, flush=True)
    return subprocess.run([sys.executable, out]).returncode


steps = nxt.get("steps") or [nxt]
rc = 0
for k, st in enumerate(steps):
    rc = run_step(st, k)
    if rc:
        break
sys.exit(rc)
