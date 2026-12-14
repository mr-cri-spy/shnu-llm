"""Kaggle GPU kernel for roadmap 3.2 (protocol: docs/experiments/PILOT-3.2.md).

Measures training throughput of the v0.2 (34M, calibration), ~70M and ~125M configs on one T4 with
synthetic batches, so it needs NO data inputs. Build with scripts/kaggle/make_kernel_dir.py (which
substitutes COMMIT); the report lands in /kaggle/working/pilot32/pilot.json for download.
"""
import os
import subprocess
import sys

COMMIT = "@@COMMIT@@"
REPO = "/kaggle/temp/shnu-llm"
OUT = "/kaggle/working/pilot32"

subprocess.run(["nvidia-smi"], check=False)
os.makedirs(os.path.dirname(REPO), exist_ok=True)
subprocess.run(["git", "clone", "-q", "https://github.com/mr-cri-spy/shnu-llm.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-q", COMMIT], check=True)
os.makedirs(OUT, exist_ok=True)
subprocess.run([sys.executable, f"{REPO}/scripts/pilot_throughput.py", "--device", "cuda",
                "--out", f"{OUT}/pilot.json"], check=True)
print("PILOT32 DONE", flush=True)
