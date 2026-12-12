# EXP-006 — Results: v0.2.0 + decayed continued training (v0.2.1 candidate)

**Verdict: PASS (G0–G3).** The candidate beats v0.2.0 on full-validation bits-per-byte and on both
repetition measures. Registration: `docs/experiments/EXP-006.md` (commit `8df4725`, gates unchanged).
Runner: `scripts/run_exp006.py` (commit `a4f8459`). Raw outputs: `evaluation/results/exp006/`.
Weights are in the private Kaggle kernel output only; never in git.

## Run
- Training: private Kaggle kernel `kirancrispy/shnu-exp006-ul-finetune` (name reused from the EXP-005
  template; **no unlikelihood loss**, α = 0), Tesla T4, 1315 s, code at `a4f8459`, inputs located by
  SHA-256. Seed 2026 (step-1 CE 2.9695 vs EXP-005's 3.0903: independent batches confirmed).
- Candidate weights SHA-256 `cac63c93…acf35` (verified after download).
- Scoring: CPU, same calls as `evaluation/evaluate.py` (seed 1337, eval_iters 100);
  tokens-per-byte 0.22709629 over 5,203,841 val bytes (identical to the v0.2.0 BPB record).
- GPU use this week after the run: 1.15 h of 30 h.

## Results
| Metric | v0.2.0 | Candidate | Change |
|---|---|---|---|
| Harness val loss | 3.175355 | **3.170830** | −0.14 % |
| Perplexity | 23.9353 | **23.8273** | −0.45 % |
| **Bits per byte** | 1.040344 | **1.038861** | −0.14 % |
| Harness repetition (`mean_repeated_ngram_frac`) | 0.0963 | **0.0225** | −77 % |
| EOS-banned content_word_rep | 0.6907 | **0.5977** | −13.5 % |
| EOS-banned distinct-2 | 0.397 | **0.449** | +13 % |

## Gates
| Gate | Rule | Result |
|---|---|---|
| G0 | v0.2.0 reproduces BPB 1.040343 (±1e-4), rep 0.0963, EOS-banned 0.6907 | **PASS** (1.040344, 0.0963, 0.6907) |
| G1 | candidate BPB ≤ 1.040343 | **PASS** (1.038861) |
| G2 | candidate harness repetition ≤ 0.10593 | **PASS** (0.0225) |
| G3 | candidate EOS-banned content_word_rep ≤ 0.6562 | **PASS** (0.5977) |

## Interpretation and caveats
1. Two independent seeds (EXP-005 control, EXP-006) now show the same direction: a 16.4 M-token
   decayed fine-tune improves v0.2.0. The BPB gain is small (0.14 %); the repetition gains are large.
2. As registered: this is extra epochs on the same WikiText-103 stream, so it is evidence about
   continued training, not about generalisation to new text. One seed for this checkpoint; 8 prompts.
3. Per the registration, a PASS makes this checkpoint a **v0.2.1 release candidate** only. Tagging,
   publishing the weights and changing the default model are owner actions.
