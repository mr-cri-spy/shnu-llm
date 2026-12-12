# EXP-004 — Results: unlikelihood fine-tuning

**Verdict: FAIL (G1).** Unlikelihood training cut long-range repetition, but by 11 % relative to the
control, short of the pre-registered 20 %. Quality held. Registration: `docs/experiments/EXP-004.md`
(commit `d37ae17`, pushed before training). Raw outputs: `evaluation/results/exp004/`. Fine-tuned
weights were kept outside the repo.

## Run
2026-12-12, CPU (4 cores), `scripts/run_exp004.py`. Base v0.2.0 `9b472cf1…`; train/val streams hash-checked
(`8b5ec7cf…`, `058b7107…`). 400 steps × 8 × 512 per arm. Wall time: control 1056 s, UL 2070 s.
Both arms' step-1 CE = 3.2063 (identical batches confirmed).

## Results
| Model | Val loss (64×512) | EOS banned: content_word_rep | EOS banned: distinct-2 | EOS allowed: content_word_rep | EOS allowed: mean length |
|---|---|---|---|---|---|
| v0.2.0 (untouched) | 3.2213 | 0.6907 | 0.397 | 0.2274 | 23.6 |
| control (α = 0) | 3.2483 | 0.6528 | 0.393 | 0.1163 | 17.4 |
| **UL (α = 1)** | **3.2746** | **0.5791** | **0.497** | 0.0774 | 14.0 |

## Gates
| Gate | Result |
|---|---|
| G0 harness | **PASS** — v0.2.0 reproduces 0.6907 exactly |
| G1 primary | **FAIL** — UL 0.5791 > limit 0.5222 (0.8 × control); actual cut −11.3 % vs control, −16.2 % vs v0.2.0 |
| G2 quality | **PASS** — UL 3.2746 ≤ limit 3.2808 (1.01 × control); +0.8 % vs control |

## What the samples show (prompt 1, EOS banned, unedited)
- v0.2.0: "…was a member of the American Society of Civil Engineers and the American Society of Civil Engineers . …"
- control: "…from the U.S. House of Representatives from the U.S. House of Representatives from the U.S. House of…"
- **UL**: "…was born in the town of Plymouth , Massachusetts , and grew up in the town of Plymouth , Massachusetts . He was educated at the Massachusetts Institute of Technology , where he studied law ."

The UL model breaks the immediate copy-loop (distinct-2 +26 % vs control) and writes new content; it
still re-mentions entities, which the content-word metric counts.

## Interpretation
1. The mechanism works in the right direction with no material quality cost, from only 1.6 M tokens
   (0.25 % of pre-training). The pre-registered bar was not met, so this is recorded as FAIL.
2. Continued training alone (control) also drifted val loss +0.8 % (constant LR 3e-5, small batch);
   any scale-up should use a decaying LR.
3. Both fine-tunes stop earlier with EOS allowed (17 and 14 tokens vs 24), a side effect to watch.

## Next (needs its own registration)
Scale the same controlled design ~10× (≈16 M tokens) on GPU with LR decay, and/or sequence-level
unlikelihood (Welleck §5.2), which penalises repeated n-grams in the model's own continuations and
targets exactly the loops seen above.
