"""Kaggle T4 kernel: EXP-015 distillation test, both arms then the gate eval (docs/experiments/EXP-015.md).

Inputs (found by walking /kaggle/input): the FineWeb-Edu shards (manifest.json + train_*.bin), the last
EXP-010 session output (exp010/checkpoints/checkpoint_latest.pt, the teacher), the tokenizer
(shnu_bpe.json) and, for a second session, the previous EXP-015 session output (exp015/<arm>/...).
Runs the EXP-015 tests, then arm A (control), arm B (distill), then scripts/eval_exp015.py once both
arms reached max_steps. Output: /kaggle/working/exp015/{A,B}/..., /kaggle/working/exp015_eval.json.
Built by scripts/kaggle/make_kernel_dir.py with --set WALL_HOURS=<total session hours>.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

COMMIT = "@@COMMIT@@"
WALL_HOURS = "@@WALL_HOURS@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/exp015"
T0 = time.time()

subprocess.run(["nvidia-smi"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
EXP = json.load(open(f"{REPO}/configs/exp015.json"))

if importlib.util.find_spec("pytest"):
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"{REPO}/tests/test_exp015.py"], cwd=REPO).returncode
    if rc:
        sys.exit(f"EXP-015 tests failed (rc={rc}); no GPU time spent on training")
else:
    print("pytest not installed; tests skipped", flush=True)

data = teacher = tokenizer = None
toks = []
prev = {}
for d, _, fs in os.walk("/kaggle/input"):
    if "manifest.json" in fs and any(f.startswith("train_") for f in fs):
        data = d
    if "checkpoint_latest.pt" in fs and "exp010" in d:
        teacher = os.path.join(d, "checkpoint_latest.pt")
    if "shnu_bpe.json" in fs:
        toks.append(os.path.join(d, "shnu_bpe.json"))
    for arm in EXP["arms"]:
        if "checkpoint_latest.pt" in fs and f"exp015/{arm}/checkpoints" in d:
            prev[arm] = os.path.join(d, "checkpoint_latest.pt")
for t in sorted(toks):      # several inputs may carry a tokenizer; use one with the registered sha256
    if hashlib.sha256(open(t, "rb").read()).hexdigest() == EXP["model"]["tokenizer_sha256"]:
        tokenizer = t
        break
missing = [n for n, v in (("fineweb shards", data), ("EXP-010 teacher", teacher),
                          ("tokenizer with the registered sha256", tokenizer)) if v is None]
if missing:
    sys.exit(f"inputs not found under /kaggle/input: {missing} (tokenizers seen: {toks})")
local = "/kaggle/temp/fineweb_shards"
if not os.path.isdir(local):
    shutil.copytree(data, local)
data = local
print("data:", data, "| teacher:", teacher, "| previous:", prev, flush=True)

ngpu = int(subprocess.run([sys.executable, "-c", "import torch;print(torch.cuda.device_count())"],
                          capture_output=True, text=True).stdout.strip() or 0)
launcher = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}"]
            if ngpu > 1 else [sys.executable])
budget = float(WALL_HOURS)
EVAL_RESERVE_H = 0.5


def left_h():
    return budget - (time.time() - T0) / 3600


done = {}
for arm, share in (("A", 0.4), ("B", 1.0)):
    wall = max(0.0, min(left_h() - EVAL_RESERVE_H, budget * share))
    out = f"{OUT}/{arm}"
    cmd = launcher + [f"{REPO}/scripts/run_exp015.py", "--arm", arm, "--data", data, "--out", out,
                      "--wall-hours", f"{wall:.3f}"]
    if EXP["arms"][arm]["teacher"]:
        cmd += ["--teacher", teacher]
    if arm in prev:
        cmd += ["--resume", prev[arm]]
    print(f"arm {arm}: wall {wall:.2f} h", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    reports = sorted(f for f in os.listdir(out) if f.startswith("session_")) if os.path.isdir(out) else []
    last = json.load(open(os.path.join(out, reports[-1]))) if reports else {}
    print(f"arm {arm} rc={rc}", json.dumps(last), flush=True)
    done[arm] = rc == 0 and last.get("finished", False)

if all(done.values()):
    rc = subprocess.run([sys.executable, f"{REPO}/scripts/eval_exp015.py",
                         "--arm-a", f"{OUT}/A/checkpoints/checkpoint_latest.pt",
                         "--arm-b", f"{OUT}/B/checkpoints/checkpoint_latest.pt", "--teacher", teacher,
                         "--data", data, "--tokenizer", tokenizer,
                         "--out", "/kaggle/working/exp015_eval.json"], cwd=REPO).returncode
    print("EXP015 EVAL rc=", rc, flush=True)
else:
    print("EXP015 not finished this session:", done, "- mount this output and run again to resume", flush=True)
print("EXP015 SESSION DONE", flush=True)
