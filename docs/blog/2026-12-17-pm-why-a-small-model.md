# Why we are building a small language model on purpose, and the three problems we want it to solve

*Build log #2 — SHNU-LLM, Mashnu AI*

Our 125M-parameter model is about a thousand times smaller than the frontier models. It will never beat them
at writing essays or solving olympiad maths. That is not the goal.

Mashnu AI builds AI agents for businesses: voice agents, WhatsApp agents and website assistants, many of them
for Indian customers. When you look at what those agents actually do all day, a different picture of "good"
appears.

## What a business agent really needs

Most turns in a customer conversation are repetitive. *What are your timings? Is my order shipped? Can I
reschedule?* A big model answers these well, but:

1. **It is slow for voice.** On a phone call, every few hundred milliseconds of delay is felt.
2. **It is expensive at volume.** Frontier-model pricing per conversation adds up fast for a small business.
3. **It is hard to keep on script.** A large general model may be fluent and still say something the business
   never approved.

So the target is not "a small ChatGPT". It is a **small specialist** that handles the common turns quickly
and cheaply, and knows when to hand a turn to a bigger model or a human.

That framing turns into three concrete research problems.

## Problem 1: small models ramble, so let them choose instead of write

Small language models generating free text drift, repeat themselves and invent things. Our earlier models
showed exactly this.

But in a business deployment, many correct replies already exist: in FAQs, past chats and approved scripts.
So instead of asking the model to *write* the answer, we ask it to **predict what the answer should mean, then
retrieve the closest approved reply**.

This is where a recent idea comes in: **LLM-JEPA** (arXiv 2509.14252). It adds a second training objective to
a language model. Besides predicting the next token, the model learns to predict the *embedding* of the
answer from the embedding of the question. If that works, the model's internal "prediction of the answer"
should land near the real answer in embedding space. That is exactly what a retrieval system needs.

To be clear: the retrieval use is **our hypothesis, not a published result**. So we wrote down how we will test
it before running anything:

- **EXP-011** fine-tunes our base model on open conversation data twice: once normally and once with the JEPA
  objective, each with 3 random seeds.
- **EXP-012** then checks how often each model's "predicted answer" retrieves the right reply from a pool.
  JEPA passes only if it beats the normal model by at least **0.1** in top-1 accuracy, wins on **all 3**
  seeds, *and* beats plain keyword matching (TF-IDF) by **0.05**.

The keyword baseline matters. If a 125M model cannot beat word overlap, it has not earned its place.

## Problem 2: knowing when to say "I'm not sure"

An agent that is right 90% of the time is only useful if it knows *which* 10% it is unsure about. Then those
turns go to a bigger model or a human, and the customer never sees the mistake.

Retrieval gives a natural confidence signal: how close the best match is. EXP-012 measures whether that
signal separates right answers from wrong ones (reported as AUROC). If it does, escalation becomes a
calibrated decision instead of a guess.

## Problem 3: tokenizers are unfair to Indian languages

Most tokenizers are trained mainly on English. Hindi, Tamil or Telugu text, and especially the code-mixed
"Hinglish" people actually type on WhatsApp, gets cut into many more tokens per word. More tokens means
slower responses, higher cost and less context for the same message.

This is one of the clearest places where a small team can do something big labs have little reason to
prioritise. Our next measurement is simple and cheap: how many tokens per word our current tokenizer spends
on Indian-language and code-mixed text, compared with English. Then we see what a tokenizer built for that mix
would save.

## Why pre-registration is part of the product

Every one of these ideas could fail. Writing the pass/fail gates *before* the experiment is how we make sure
a failure is reported as a failure. A business deploying an AI agent deserves claims that were tested that
way.

## Where things stand

- The base model is **61.6% trained** (step 47,371 of 76,900; best validation loss 2.8939). It pauses until
  the free GPU quota refreshes.
- EXP-011 and EXP-012 are registered, and their code is written and tested on CPU. They wait for the base
  model.
- The tokenizer measurement is next.

We will publish each result as it comes, including the ones that do not work.

---

*SHNU-LLM is built by Mashnu AI. Ideas marked as hypotheses are untested; numbers come from our own logs.*
