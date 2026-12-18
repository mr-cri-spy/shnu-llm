# EXP-013 — Results: the Indic token tax

**Verdict: PASS** (G0 ✓, G1 ✓, G2 ✓). Run 2026-12-17 01:35 UTC on CPU, with the registration in
`docs/experiments/EXP-013.md` (committed before the run).
**Raw result:** `evaluation/results/exp013/result.json`.

## Integrity (G0)
- Tokenizer sha256 `1bf9397a…d1ac017`: matches EXP-010. The file comes from Kaggle dataset
  `kirancrispy/shnu-llm-v02`, `run (1)/tokenizer/shnu_bpe.json`.
- 300 articles per language, 2,000 Hinglish pairs (all non-empty), all counts > 0.
- sha256 of the fetched text: `c3e9c88e988a7a87…` (full value in the JSON).

## SHNU tokenizer (gated)
| Language | Tokens / word | Ratio to English | Chars / token | Words in a 512-token context |
|---|---|---|---|---|
| English | 1.6101 | 1.00 | 3.93 | 318.0 |
| Hindi | 12.9915 | **8.07** | 0.42 | 39.4 |
| Bengali | 17.3272 | 10.76 | 0.41 | 29.5 |
| Marathi | 17.2642 | 10.72 | 0.41 | 29.7 |
| Tamil | 23.3927 | 14.53 | 0.40 | 21.9 |
| Telugu | 20.1133 | 12.49 | 0.40 | 25.5 |

The last column is 512 divided by tokens per word.

**Hinglish, paired by meaning:** 2,000 pairs, 30,247 English tokens vs 51,602 Hinglish tokens. The paired
ratio is **1.706**.

- G1: Hindi ratio 8.0688 ≥ 2.0 ✓
- G2: Hinglish paired ratio 1.706 ≥ 1.2 ✓

## GPT-2 tokenizer (reference, not gated)
| Language | Tokens / word | Ratio to English |
|---|---|---|
| English | 1.4064 | 1.00 |
| Hindi | 8.3373 | 5.93 |
| Bengali | 13.7214 | 9.76 |
| Marathi | 11.0805 | 7.88 |
| Tamil | 24.2092 | 17.21 |
| Telugu | 20.9538 | 14.90 |

GPT-2 Hinglish paired ratio: 1.6544.

## Reading
- The tax is much larger than the gate. Our tokenizer spends **8×** as many tokens per word on Hindi as on
  English, and **10–15×** on Bengali, Marathi, Tamil and Telugu. At under 0.5 characters per token, Indic text
  is being split below the character level: each Devanagari or Tamil character is 3 UTF-8 bytes, and the BPE
  has learned almost no merges for them.
- In a 512-token context the model sees about **318** English words but only about **39** Hindi words and
  **22** Tamil words.
- Romanized Hinglish costs **1.7×** English for the same meaning. That is much less than native script, but
  still a 70% surcharge on every WhatsApp-style message.
- An English-centric reference tokenizer (GPT-2) shows the same pattern, so this is a property of
  English-trained BPE in general, not a bug in ours.

## What this triggers (per the registration)
PASS means an Indic/code-mixed tokenizer experiment is justified. It will be registered separately. It
should compare fertility on the same text, and later model quality per token, because a cheaper tokenizer is
only useful if the model trained with it is at least as good.

## Limitations
These are the registered ones, unchanged:
- Wikipedia is formal text.
- Whitespace words are a rough unit across scripts.
- The Hinglish data is translated, not organic chat.
- Fertility measures cost, not quality.
