"""Kaggle CPU kernel: EXP-010 gate evaluation (docs/experiments/EXP-010.md, section 5).

No GPU quota is used. Inputs, all found by walking /kaggle/input:
  - kernel source: the final EXP-010 session (exp010/checkpoints/checkpoint_latest.pt, step 76,900);
  - kernel source: the data kernel (fineweb_shards: manifest.json + val_*.bin);
  - kernel source: the EXP-006 kernel, for the v0.2.1 candidate (sha256 = configs/exp010.json baseline);
  - dataset: the one holding the SHNU tokenizer (sha256 = configs/exp010.json model.tokenizer_sha256).
Runs scripts/eval_exp010.py on CPU at the pinned commit. Output:
/kaggle/working/exp010_eval/{exp010_eval.json, kernel_inputs.json}.
Build with scripts/kaggle/make_kernel_dir.py --cpu-only.
"""
import hashlib
import json
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/exp010_eval"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def find_inputs(root, baseline_sha, tokenizer_sha):
    """Paths of the four inputs. Exits naming whatever is missing, or if two different EXP-010
    checkpoints are mounted (the gates are measured on one run's final checkpoint only)."""
    data, ckpts, pts, jsons = None, [], [], []
    for d, _, fs in os.walk(root):
        if "manifest.json" in fs and any(f.startswith("val_") for f in fs):
            data = d
        for f in fs:
            p = os.path.join(d, f)
            if f == "checkpoint_latest.pt" and "exp010" in d:
                ckpts.append(p)
            elif f.endswith(".pt") and "exp010" not in d and os.path.getsize(p) < 1 << 30:
                pts.append(p)
            elif f.endswith(".json") and os.path.getsize(p) < 50_000_000:
                jsons.append(p)
    missing = []
    if data is None:
        missing.append("fineweb_shards (manifest.json + val_*.bin)")
    if not ckpts:
        missing.append("EXP-010 checkpoint (exp010/checkpoints/checkpoint_latest.pt)")
    baseline = next((p for p in sorted(pts) if sha256(p) == baseline_sha), None)
    if baseline is None:
        missing.append(f"v0.2.1 candidate with sha256 {baseline_sha}")
    tokenizer = next((p for p in sorted(jsons) if sha256(p) == tokenizer_sha), None)
    if tokenizer is None:
        missing.append(f"tokenizer with sha256 {tokenizer_sha}")
    if missing:
        sys.exit(f"not found under {root}: " + "; ".join(missing))
    if len(ckpts) > 1 and len({sha256(p) for p in ckpts}) > 1:
        sys.exit("more than one EXP-010 checkpoint is mounted; attach only the final session's output:\n  "
                 + "\n  ".join(sorted(ckpts)))
    return {"ckpt": sorted(ckpts)[0], "data": data, "baseline": baseline, "tokenizer": tokenizer}


def check_final(ckpt, max_steps):
    """Step of the checkpoint; exits unless it is the run's final step. G0 needs step == max_steps,
    so evaluating an unfinished session would record a FAIL by accident."""
    import torch
    step = torch.load(ckpt, map_location="cpu", weights_only=False).get("step")
    if step != max_steps:
        sys.exit(f"checkpoint is at step {step}, not the final {max_steps}; attach the final "
                 "session's output (the gates are measured once, at the end)")
    return step


def main():
    os.makedirs(os.path.dirname(REPO), exist_ok=True)
    subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
    subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
    exp = json.load(open(f"{REPO}/configs/exp010.json"))
    inp = find_inputs("/kaggle/input", exp["baseline"]["sha256"], exp["model"]["tokenizer_sha256"])
    print("inputs:", json.dumps(inp, indent=2), flush=True)

    step = check_final(inp["ckpt"], exp["train"]["max_steps"])
    os.makedirs(OUT, exist_ok=True)
    record = {"commit": COMMIT, "inputs": inp, "exp010_ckpt_step": step,
              "exp010_ckpt_sha256": sha256(inp["ckpt"])}
    json.dump(record, open(f"{OUT}/kernel_inputs.json", "w"), indent=2)
    print("exp010 checkpoint sha256:", record["exp010_ckpt_sha256"], flush=True)
    rc = subprocess.run([sys.executable, f"{REPO}/scripts/eval_exp010.py", "--ckpt", inp["ckpt"],
                         "--baseline", inp["baseline"], "--data", inp["data"], "--tokenizer", inp["tokenizer"],
                         "--out", f"{OUT}/exp010_eval.json", "--device", "cpu"]).returncode
    print("EXP010 EVAL DONE rc=", rc, flush=True)
    sys.exit(rc)


# Always runs on Kaggle, however the script is executed; tests set this to import find_inputs() only.
if os.environ.get("SHNU_KERNEL_IMPORT_ONLY") != "1":
    main()
