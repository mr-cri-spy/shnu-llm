"""Kaggle T4 kernel: one EXP-010 training session (docs/experiments/EXP-010.md).

Inputs (kernel_sources): the data kernel (fineweb_shards/manifest.json) and, from the second session
on, the previous session kernel (exp010/checkpoints/checkpoint_latest.pt). Both are found by walking
/kaggle/input. Output: /kaggle/working/exp010/{checkpoints/checkpoint_latest.pt, session_*.json, logs/}.
Built by scripts/kaggle/make_kernel_dir.py with --set WALL_HOURS=<h>.
"""
import hashlib
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
WALL_HOURS = "@@WALL_HOURS@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/exp010"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def find_inputs(root="/kaggle/input"):
    """(data dir, checkpoint to resume or None). Exits if the shards are missing, or if two
    different EXP-010 checkpoints are mounted (e.g. r3 and r4 both attached after "Copy & Edit"):
    which one the walk saw last would silently decide the resume step."""
    data, ckpts = None, []
    for d, _, fs in os.walk(root):
        if "manifest.json" in fs and any(f.startswith("train_") for f in fs):
            data = d
        if "checkpoint_latest.pt" in fs and "exp010" in d:
            ckpts.append(os.path.join(d, "checkpoint_latest.pt"))
    if data is None:
        sys.exit(f"fineweb_shards (manifest.json + train_*.bin) not found under {root}")
    if len(ckpts) > 1 and len({sha256(p) for p in ckpts}) > 1:   # one output mounted twice is fine
        sys.exit("more than one EXP-010 checkpoint is mounted; attach only the previous session's "
                 "output:\n  " + "\n  ".join(sorted(ckpts)))
    return data, (sorted(ckpts)[0] if ckpts else None)


def main():
    subprocess.run(["nvidia-smi"], check=False)
    os.makedirs(os.path.dirname(REPO), exist_ok=True)
    subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)

    data, resume = find_inputs()
    if resume:   # the previous session's report sits next to its checkpoints/ directory; log only
        prev = os.path.dirname(os.path.dirname(resume))
        for f in sorted(os.listdir(prev)):
            if f.startswith("session_") and f.endswith(".json"):
                try:
                    s = json.load(open(os.path.join(prev, f)))
                    print(f"resuming after {f}: end_step {s.get('end_step')}", flush=True)
                except (OSError, ValueError) as e:
                    print(f"could not read {f}: {e!r}", flush=True)
    # Random reads from the mounted input disk cost ~1.5 s/step in session s1 (7,795 tok/s vs 12,303
    # on synthetic batches). Copy the shards to local disk once; the page cache then holds them.
    import shutil
    import time
    t = time.time()
    local = "/kaggle/temp/fineweb_shards"
    if not os.path.isdir(local):
        shutil.copytree(data, local)
    data = local
    print(f"shards copied to {local} in {time.time() - t:.0f}s", flush=True)
    print("data:", data, "| resume:", resume, flush=True)
    # Kaggle's "GPU T4 x2" machine has two T4s; sessions up to r2 used only GPU 0. One process per GPU
    # (DDP via torchrun) roughly doubles training per quota hour with the same 64-sequence global batch.
    ngpu = int(subprocess.run([sys.executable, "-c", "import torch;print(torch.cuda.device_count())"],
                              capture_output=True, text=True).stdout.strip() or 0)
    launcher = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ngpu}"]
                if ngpu > 1 else [sys.executable])
    print("GPUs:", ngpu, "| launcher:", " ".join(launcher[1:]) or "python", flush=True)
    cmd = launcher + [f"{REPO}/scripts/run_exp010.py", "--data", data, "--out", OUT,
                      "--wall-hours", str(float(WALL_HOURS))]
    if resume:
        cmd += ["--resume", resume]
    rc = subprocess.run(cmd).returncode
    for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if f.startswith("session_"):
            print(f, json.load(open(os.path.join(OUT, f))), flush=True)
    print("EXP010 SESSION DONE rc=", rc, flush=True)
    sys.exit(rc)


# Always runs on Kaggle, however the script is executed; tests set this to import find_inputs() only.
if os.environ.get("SHNU_KERNEL_IMPORT_ONLY") != "1":
    main()
