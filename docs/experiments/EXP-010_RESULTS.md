# EXP-010 results: 125M on FineWeb-Edu

**Verdict: FAIL (G2, G3).** The 125M model predicts FineWeb-Edu text far better than v0.2.1, but its
greedy output loops on repeated phrases and never ends on its own.

Training: 76,900 steps (2.52B tokens) over sessions s1 to r6 on Kaggle T4 (r5 and r6 on T4 x2 with DDP);
final val loss 2.751988 (session_073787-076900.json). Checkpoint sha256 `3c90b2f0…93ce24`.
Eval: `scripts/eval_exp010.py` at commit `19d2948`, Kaggle notebook `kirancrispy/shnu-exp010-eval`
version 2, 2026-12-23. Tokenizer sha256 matches the pin.

| | EXP-010 (125M) | v0.2.1 (34M, EXP-006) |
|---|---|---|
| FineWeb-Edu val BPB (400 windows) | **1.020989** | 2.233942 |
| Greedy `mean_repeated_ngram_frac` | 0.4791 | 0.0225 |
| EOS-banned `content_word_rep` | 0.6294 | 0.5977 |
| EOS-banned `distinct_2` | 0.4747 | 0.4487 |

| Gate | Rule | Result |
|---|---|---|
| G0 | step 76,900; losses and loss scales finite | pass (38 evals) |
| G1 | BPB <= 2.233942 - 0.05 | pass |
| G2 | greedy repetition <= 0.10593 | **fail (0.4791)** |
| G3 | EOS-banned content_word_rep <= 0.5977 | **fail (0.6294)** |

v0.2.1's low greedy repetition came from the EXP-006 unlikelihood fine-tune; EXP-010 is a raw base
model. Its greedy repetition equals its EOS-banned repetition, so it never emits EOS greedily. The base
is a strong starting point for that fine-tune, which needs its own registration. Note that v0.2.1 was
trained on WikiText-103, so the G1 comparison is out of domain for the baseline.
