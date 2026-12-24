# EXP-016 results — general chat + tool-call SFT ("SHNU GPT")

Run: Kaggle notebook `kirancrispy/shnu-gpt` version 2, GPU T4 x2, commit
`56795546408c1b930ac724e55af9655488f21d28`, 4653.8 s wall (training 3663.8 s), 2026-12-23 UTC.
Version 1 (commit c26a2fe) stopped before training: one smoke test used block_size 128
and a 146-token tool conversation; fixed in 5679554 (test only).

Base: frozen dataset `kirancrispy/shnu-125m-base-exp010-frozen` v1, `checkpoint_latest.pt`
(step 76,900). `base_sha256_ok: true` — the base file was only read.

## Data (built on Kaggle, block 512)

| split | conversations | tokens | tool-call conversations |
|---|---|---|---|
| train | 40,641 (oasst1 2,827 · dolly 13,603 · glaive 24,211) | 12,665,315 | 11,978 |
| val | 2,283 (oasst1 156 · dolly 265 · glaive 1,862) | 834,357 | 923 |

Revisions: oasst1 fdf72ae…, dolly bdd27f4… (sha256 2df90833…), glaive e7f4b64… (sha256 e9b5d671…).
Dropped for not fitting 512 tokens: oasst1 655, dolly 1,143, glaive 5,102 (+687 unparsed).

## Metrics

| metric | EXP-010 base | SHNU GPT (EXP-016) | gate | result |
|---|---|---|---|---|
| steps done / planned | — | 5082 / 5082, all losses finite | G0 | pass |
| FineWeb BPB | 1.020989 | 1.106216 | ≤ base + 0.1 (1.120989) and ≤ 2.183942 | G1 pass |
| harness greedy repeated n-gram frac | 0.4791 | 0.2814 | ≤ 0.10593 | G2 **fail** |
| EOS-banned content_word_rep | 0.6294 | 0.4792 | ≤ 0.5977 | G3 pass |
| chat repeated n-gram frac (200 held-out) | — | 0.2559 (stop rate 0.445) | ≤ 0.10593 | G4 **fail** |
| tool valid-call rate (200 cases) | — | 0.965 | ≥ 0.8 | G5 pass |
| right tool / exact call / false call (100 no-call) | — | 0.965 / 0.875 / 0.05 | — | — |
| SFT val loss | — | 1.062229 | — | — |

**Verdict: PASS = false** (G2, G4 fail). Tool calling works; greedy repetition is roughly
halved versus EXP-010 but still 2.5× the v0.2.1 level, and the model stops on its own in
under half of chat replies.

Output: `/kaggle/working/exp016/exp016_sft.pt` (+ `exp016_result.json`) in the notebook's
output (502 MB), separate from the frozen base.
