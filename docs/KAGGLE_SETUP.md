# Kaggle GPU path (option A) — owner setup checklist

Goal: let scheduled cycles run **private** Kaggle kernels on the free T4 quota (~30 GPU-h/week,
approximate; Kaggle may change it). Cost: free. Needs the owner's account.

1. Kaggle → Settings → API → create a token. Verify your phone number (GPU access needs it).
2. In the Claude Code cloud environment settings add `KAGGLE_USERNAME` and `KAGGLE_KEY`
   (or `KAGGLE_API_TOKEN` for the newer token format). Never paste them in chat or commit them.
3. Network policy: allow `kaggle.com` and `www.kaggle.com`.
4. Upload the v0.2.0 / EXP-001 checkpoint bundle as a **private** Kaggle dataset
   (cycles will never create public datasets or kernels).
5. Check: `python scripts/check_kaggle.py` (presence only) then `python scripts/check_kaggle.py --online`
   (one read-only API call).

Rules cycles follow: kernels/datasets private; sessions ≤ ~5 h with checkpoint/resume
(`scripts/resume.py`); no money spent; any result reported only from real kernel logs.
