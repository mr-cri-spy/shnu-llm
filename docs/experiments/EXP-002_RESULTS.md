# EXP-002 — Results (decoding-side repetition control)

**Verdict under the registered rules: PASS (G0–G3), selected setting S3 (`no_repeat_ngram_size=3`).**
**Read with the caveat below: the pass rests on the setting the registration itself called
nearly tautological for the metric. Every non-tautological control failed G1.**

Registration: `docs/experiments/EXP-002.md`, `configs/exp002.json` (unchanged).
Raw outputs: `evaluation/results/exp002/exp002_v0.2.0.json`, `exp002_EXP-001.json`.

## Run
- Date: 2026-12-12, CPU (cloud session), `scripts/run_exp002.py`, branch `autonomous/dev`.
- Wall time: 12.8 s for the v0.2.0 grid (`time`); EXP-001 similar.
- Inputs fetched read-only from the owner's Kaggle with the Kaggle CLI, hashes checked before use:

| Input | Source | SHA-256 | Matches record |
|---|---|---|---|
| v0.2.0 `checkpoint_latest.pt` (step 20000) | kernel output `kirancrispy/shnu-v02` | `9b472cf1…cf7e` | yes (`configs/exp002.json`, v0.2.0 MANIFEST) |
| EXP-001 `checkpoint_latest.pt` (step 20000) | dataset `kirancrispy/shnu-v03-exp001-checkpoints` | `29d59e7a…c511` | yes (EXP-001 report §5, UPLOAD_MANIFEST) |
| Tokenizer `shnu_bpe.json` | dataset `kirancrispy/shnu-llm-v02` | `1bf9397a…c017` | yes (EXP-001 report §3) |

## Results — `mean_repeated_ngram_frac` (gated) and diagnostics (not gated)

| Setting | v0.2.0 rep | v0.2.0 distinct-1 / -2 | EXP-001 rep | EXP-001 distinct-1 / -2 | EXP-001 max consec. repeat |
|---|---|---|---|---|---|
| S0 baseline | **0.0963** | 0.7939 / 0.8671 | **0.5956** | 0.2748 / 0.3625 | 1 |
| S1 penalty 1.1 | 0.0581 | 0.8319 / 0.9032 | 0.3340 | 0.4456 / 0.5974 | 1 |
| S2 penalty 1.2 | 0.0339 | 0.8898 / 0.9557 | 0.1252 | 0.6070 / 0.8007 | 1 |
| S3 no-repeat 3-gram | 0.0000 | 0.8008 / 0.9255 | 0.0000 | 0.5136 / 0.8088 | 1 |
| S4 no-repeat 4-gram | 0.0368 | 0.8009 / 0.8983 | 0.1337 | 0.4592 / 0.7107 | 1 (v0.2.0: 2) |

## Gates (as registered, limit 0.10593)
| Gate | Result |
|---|---|
| G0 harness integrity | **PASS** — S0 reproduces 0.0963 and 0.5956 exactly (tolerance ±0.0005), on CPU where the originals were T4 |
| G1 primary | **PASS via S3** — S1 0.3340 ✗, S2 0.1252 ✗, S3 0.0000 ✓ (first passing in listed order) |
| G2 guardrail | **PASS** — v0.2.0 under S3: 0.0000 |
| G3 weights | **PASS** — both checkpoints' SHA-256 identical before and after |

## Caveat (registration §6 applies)
`no_repeat_ngram_size=3` makes a 3-gram repeat impossible, so a 3-gram repetition metric of 0.0 is
by construction. The evidence that matters is the non-tautological controls: repetition penalty
1.2 cut EXP-001 from 0.5956 to 0.1252 (−79%) but stayed above the limit; the 4-gram ban reached
0.1337. Diversity rose sharply under every control (EXP-001 distinct-2 0.36 → 0.71–0.81).

Unedited EXP-001 samples (first prompt), for human reading:
- S0: "The history of the United States is a very important part of the history of the United States. The history of the United States is a very important part of…"
- S2: "The history of the United States is a very important part of our history. In the past, we have been able to see that the United States was a nation that had no political power…"
- S3: "The history of the United States is a very important part of the history of American history. The United States was the first nation to be recognized as a nation by the United Nations…"

## Conclusions
1. Decoding controls substantially reduce EXP-001's looping without touching weights; S3 is the
   documented recommendation under the registered rule, with the caveat above.
2. The loops are largely a decoding-time phenomenon of greedy search on this model, but a
   penalty alone (S1, S2) does not bring EXP-001 to v0.2.0's level, so a training/data cause is
   not ruled out.
3. EXP-001 is **still not accepted** as a baseline: its BPB guardrail failed independently
   (1.091728 > 1.06114986) and decoding cannot change BPB.
4. Suggested next (not registered here): evaluate with a non-n-gram repetition metric (e.g. a
   longer-window or token-level metric) so a no-repeat ban cannot pass trivially.
