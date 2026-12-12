"""Credential smoke test for the Kaggle GPU path. Trains nothing, creates nothing.

Prints which credentials are present (never their values), then optionally makes ONE
read-only API call (`kaggle kernels list --mine`) to prove they work and that the
network policy allows kaggle.com.
Usage: python scripts/check_kaggle.py [--online]
"""
import os
import subprocess
import sys


def credential_status(env=None):
    env = os.environ if env is None else env
    has_user = bool(env.get("KAGGLE_USERNAME"))
    has_key = bool(env.get("KAGGLE_KEY") or env.get("KAGGLE_API_TOKEN"))
    return {"KAGGLE_USERNAME": has_user, "KAGGLE_KEY_or_API_TOKEN": has_key, "ready": has_user and has_key}


def main(argv):
    st = credential_status()
    for k, v in st.items():
        print(f"{k}: {'present' if v else 'MISSING'}")
    if not st["ready"]:
        print("Not ready: add the variables in the cloud environment settings (see docs/KAGGLE_SETUP.md).")
        return 2
    if "--online" in argv:
        r = subprocess.run(["kaggle", "kernels", "list", "--mine", "--page-size", "1"],
                           capture_output=True, text=True, timeout=60)
        print("online check exit code:", r.returncode)
        print((r.stdout or r.stderr)[:500])
        return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
