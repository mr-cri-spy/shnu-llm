# EXP-003 — Results

**Verdict: FAIL.** No decoding setting brings EXP-001's content-word repetition within the
pre-registered limit. Registration: `docs/experiments/EXP-003.md` (commit `e1e04b8`, pushed before
this run). Raw outputs with every generation: `evaluation/results/exp003/`.

## Run
2026-12-12, CPU, `scripts/run_exp003.py`. Same checkpoints as EXP-002, SHA-256 re-checked:
v0.2.0 `9b472cf1…cf7e`, EXP-001 `29d59e7a…c511`.

## Primary metric: mean `content_word_rep` (limit L = 1.1 × 0.2274 = **0.2501**)

| Setting | v0.2.0 | EXP-001 | EXP-001 ≤ L? |
|---|---|---|---|
| S0 baseline | 0.2274 | 0.7214 | no |
| S1 penalty 1.1 | 0.1846 | 0.5547 | no |
| S2 penalty 1.2 | 0.1489 | **0.3279** (best) | no |
| S3 no-repeat 3-gram | 0.2083 | 0.3668 | no |
| S4 no-repeat 4-gram | 0.2167 | 0.4367 | no |

## Gates
| Gate | Result |
|---|---|
| G0 harness | **PASS** — S0 repeated_ngram_frac 0.0963 / 0.5956, identical to EXP-002 |
| G1 primary | **FAIL** — best EXP-001 value 0.3279 (S2) > 0.2501 |
| G2 guardrail | n/a (nothing selected) |
| G3 weights | **PASS** — hashes unchanged and equal to the registered values |

## Diagnostics (not gated)
| Setting | EXP-001 word_rep2 | EXP-001 zlib_ratio | v0.2.0 zlib_ratio |
|---|---|---|---|
| S0 | 0.670 | 0.301 | 0.923 |
| S2 | 0.219 | 0.546 | 0.990 |
| S3 | 0.204 | 0.553 | 0.930 |

S3 removes exact phrase loops but leaves topic loops; sample (EXP-001, S3, prompt 2): "…the world's
largest producer of oil. The oil industry was the first to be established in the United Kingdom. The
first oil companies were established in England…"

## Confound not covered by the registration
Mean output length: v0.2.0 ≈ 22–25 tokens, EXP-001 85 tokens (v0.2.0 stops at EOS early; EXP-001
runs to the cap, as the EXP-001 report already noted). Content-word repetition rises with length, so
the gap overstates EXP-001's per-token looping. The verdict is recorded as FAIL under the registered
rule; a length-matched comparison (truncate both to the same token count) is the obvious next test
and would need its own registration.

## Conclusions
1. EXP-002's S3 "pass" does not survive a metric it cannot game: decoding controls cut EXP-001's
   looping by up to 55 % (0.7214 → 0.3279) but not to v0.2.0's level.
2. Together with the failed BPB guardrail, this points at the EXP-001 **model** (data mix), not just
   greedy decoding. EXP-001 stays rejected; v0.2.0 stays the baseline.
3. If a decoding default is wanted for v0.2.0 anyway, S2 (penalty 1.2) improved every v0.2.0
   diagnostic and is the only setting that helps both models on all metrics.

## Follow-up analysis (post-hoc, 2026-12-12) — the length confound decides it
Not registered; analyses of saved and fresh greedy outputs to test the confound above.

1. **Length-matched** (`scripts/length_matched_exp003.py` → `evaluation/results/exp003/length_matched.json`):
   each output cut to the shorter of it and v0.2.0's S0 output (~18–20 words). EXP-001 content_word_rep
   is then **0.1229** at S0 vs v0.2.0 **0.2274** — EXP-001 is *not* more repetitive in the text
   v0.2.0 actually writes.
2. **EOS banned** (`scripts/eos_banned_greedy.py` → `evaluation/results/exp003/eos_banned_greedy.json`):
   both models forced to write all 80 tokens greedily. v0.2.0 **0.6907** vs EXP-001 **0.7214**;
   v0.2.0 loops the same way ("…the American Society of Civil Engineers and the American Society of
   Civil Engineers…").

**Revised reading:** the EXP-001 repetition guardrail failure (and this FAIL) is driven by *stopping
behaviour* — v0.2.0 emits EOS early, EXP-001 runs to the cap — not by a stronger tendency to loop.
Greedy decoding loops on both models once they run long. This does **not** rescue EXP-001: its BPB
guardrail failed independently (1.091728 > 1.06115). It does mean the repetition guardrail, as
defined, mostly measured output length, and future gates should length-normalise or ban EOS.
