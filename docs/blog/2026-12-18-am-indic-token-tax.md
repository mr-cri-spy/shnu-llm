# The hidden tax on Indian-language AI: our tokenizer spends 8× more on Hindi and 14× more on Tamil

*Build log #3 — SHNU-LLM, Mashnu AI*

Every language model reads text as **tokens**, chunks of characters picked by a *tokenizer*. Cost, speed and
memory are all counted in tokens. So here is a simple question that matters a lot for anyone building AI for
India:

**How many tokens does the same amount of meaning cost in Hindi, Tamil or Hinglish, compared with English?**

We measured it on our own tokenizer. We wrote the pass/fail rules down *before* measuring. The answer was
worse than we guessed.

## The setup

- **Tokenizer:** the one our 125M model is training with. It has 16,000 tokens and was learned from English
  web text. We checked its checksum against the training run.
- **Text:** the first 2,000 characters of 300 Wikipedia articles each in English, Hindi, Bengali, Marathi,
  Tamil and Telugu.
- **Hinglish:** 2,000 sentence pairs from an open English↔Hinglish dataset. Each pair says the same thing,
  once in English and once in romanized Hindi, the way people type on WhatsApp.
- **Our bet, registered in advance:** Hindi would cost at least 2× English per word, and Hinglish at least
  1.2× English for the same meaning.

## The result

| Language | Tokens per word | vs English | Words that fit in 512 tokens |
|---|---|---|---|
| English | 1.61 | 1× | 318 |
| Hindi | 12.99 | **8.1×** | 39 |
| Bengali | 17.33 | 10.8× | 30 |
| Marathi | 17.26 | 10.7× | 30 |
| Telugu | 20.11 | 12.5× | 26 |
| Tamil | 23.39 | **14.5×** | 22 |

And for Hinglish, comparing the same 2,000 sentences: **1.71× the tokens of English**.

Our 2× guess for Hindi was far too optimistic. It is 8×.

## Why this happens

English-trained tokenizers learn efficient chunks for English words: "the", "ing", "tion". Devanagari or Tamil
characters barely appear in their training data, so they get no chunks of their own. They fall back to raw
bytes. Each of these characters is 3 bytes in UTF-8, so a single Hindi letter can become two or three tokens.
We measured **under half a character per token** for every Indian script.

This is not a quirk of our tokenizer. We ran GPT-2's tokenizer as a reference and it shows the same pattern:
5.9× for Hindi, 17.2× for Tamil.

## Why a business should care

For an AI agent talking to Indian customers, the token tax hits three ways at once:

1. **Cost.** Usage-priced AI bills by the token. At these ratios, the same conversation in Tamil can cost many
   times what it costs in English.
2. **Speed.** Models generate one token at a time. More tokens per word means slower replies, which a caller
   notices on a voice line.
3. **Memory.** Our model reads 512 tokens at once: 318 English words, but only 39 Hindi words or 22 Tamil words.
   A customer's last few messages can literally fall out of the model's view.

Even Hinglish, the cheapest of the Indian options, is a **70% surcharge** on every message.

## What we are doing about it

Our pre-registered rule says that if the tax clears our bar, an Indian-language tokenizer is worth building.
It cleared it by a wide margin. So the next experiment is a tokenizer trained on a mix of English, Indian
scripts and code-mixed text, measured on exactly the same text as today.

One caution we are holding ourselves to: **fewer tokens is not automatically better.** A tokenizer that
compresses Hindi well is only a win if the model trained with it understands Hindi at least as well. We will
measure that too, and publish it either way.

---

*Every number here comes from our run log; the raw result file and registration are in our repository.
Data: Wikipedia (CC BY-SA 3.0) and findnitai/english-to-hinglish (Apache-2.0).*
