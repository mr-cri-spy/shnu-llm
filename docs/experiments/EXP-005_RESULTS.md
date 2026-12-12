# EXP-005 — Results: unlikelihood fine-tune at 10× scale with LR decay

**Verdict: FAIL (G1).** At 10× scale with LR decay, plain continued training (the control) removed
most of the repetition that unlikelihood removed in EXP-004; UL's extra cut over the control shrank to
4 %. Registration: `docs/experiments/EXP-005.md` (commit `a48c705`, pushed before the GPU job).
Raw outputs: `evaluation/results/exp005/` (eval, training logs, Kaggle kernel log). Weights stay in the
private Kaggle kernel output and cloud scratch; never in git.

## Run
- Training: private Kaggle kernel `kirancrispy/shnu-exp005-ul-finetune` (Tesla T4), code cloned at
  `a48c705`, inputs located by SHA-256 (`kernel_inputs.json`). Control 1283 s, UL 1469 s; 0.78 GPU-h
  of the 30 h weekly quota. Both arms' step-1 CE = 3.0903 (identical batches).
- Weights SHA-256 (verified after download): control `3bba8b9a…8b70`, UL `602e7b15…d7be`.
- Scoring: CPU, cloud session, `scripts/run_exp005.py eval`, val loss over 256 × 512 windows.

## Results
| Model | Val loss | EOS banned: content_word_rep | EOS banned: distinct-2 | EOS allowed: content_word_rep | EOS allowed: length |
|---|---|---|---|---|---|
| v0.2.0 | 3.1848 | 0.6907 | 0.397 | 0.2274 | 23.6 |
| **control** (α = 0, LR decay) | **3.1799** | 0.6105 | 0.495 | 0.1300 | 14.3 |
| UL (α = 1, LR decay) | 3.2065 | 0.5867 | 0.482 | 0.0530 | 14.4 |

## Gates
| Gate | Result |
|---|---|
| G0 harness | **PASS** — v0.2.0 reproduces 0.6907 |
| G1 primary | **FAIL** — UL 0.5867 > 0.4884 (0.8 × control); cut vs control −3.9 % |
| G2 quality | PASS — UL 3.2065 ≤ 3.2117 |
| G3 ship | PASS — UL 3.2065 ≤ 3.2167 (1.01 × v0.2.0) |

## Samples (prompt 1, EOS banned, unedited)
- control: "…a member of the United States House of Representatives from the United States House of Representatives from…"
- UL: "…a member of the United States House of Representatives from Ohio 's 6th congressional district , which included the state 's 6th congressional district . …"

## Interpretation
1. **EXP-004's effect did not scale.** At 1.6 M tokens/constant LR the control barely moved (0.6528);
   at 16.4 M tokens with LR decay the control itself fell to 0.6105, and UL added only a 4 % cut while
   costing +0.8 % val loss. Token-level UL at α = 1 is not worth carrying forward as-is.
2. **The control is the useful by-product:** a short decayed fine-tune of v0.2.0 gave slightly *better*
   val loss (3.1799 vs 3.1848, −0.15 %) **and** less long-range repetition (−11.6 %). That is a
   candidate v0.2.1 — but it was not the registered hypothesis, needs the full BPB harness, and must be
   registered as its own experiment before any claim.
3. Both fine-tunes stop earlier with EOS allowed (~14 tokens vs 24); worth tracking.

## Next
- EXP-006 (proposed): register "v0.2.0 + decayed continued training" as a candidate, evaluate with the full
  v0.2.0 BPB/perplexity harness, gate against v0.2.0.
- Repetition: target the loop directly with *sequence-level* unlikelihood on the model's own greedy
  continuations (Welleck §5.2), which token-level UL does not reach.
