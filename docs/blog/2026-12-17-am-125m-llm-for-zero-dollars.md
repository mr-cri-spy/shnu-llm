# We are training a 125M-parameter language model from scratch for $0. Here is what 47,000 steps taught us.

*Build log #1 — SHNU-LLM, Mashnu AI*

Most "we built an LLM" posts are fine-tunes of someone else's model. This one is not. SHNU-LLM starts from
random weights, uses our own tokenizer and our own training code, and runs entirely on free GPU time.
We are a small startup with no compute budget, so every design choice below comes from one constraint:
**30 free GPU-hours a week.**

This post is the honest engineering log: what we built, what broke, and the numbers so far.

## The model

| | |
|---|---|
| Parameters | 125,559,552 |
| Layers / heads / width | 16 / 12 / 768 |
| Context | 512 tokens |
| Vocabulary | 16,000 (our own BPE tokenizer) |
| Data | FineWeb-Edu (educational web text) |
| Training budget | 2,519,859,200 tokens (≈ 20 tokens per parameter) |
| Hardware | Kaggle's free Tesla T4 GPUs |

The 20-tokens-per-parameter budget is deliberate. It is the compute-optimal ratio from the scaling-law
literature: for a fixed amount of compute it gives the best model, rather than the biggest one or the one
trained longest.

## Constraint: a model that can only train in 10-hour pieces

A free Kaggle session can run for a limited time, and the weekly quota is 30 GPU-hours. So the run is not one
job. It is a chain of sessions. Each one resumes from the previous session's checkpoint, trains until its
time limit, and saves again.

That sounds simple. It is where most of our bugs lived.

## Lesson 1: we threw away a working run to be able to prove it

Our first session trained fine: loss went from 9.84 to 4.42 with no instability. We deleted it anyway.

The code had not seeded the model's random initialisation, and it did not record a fingerprint of the
starting weights. So we could not *prove* the model started from random weights rather than from something
else. For a project whose whole claim is "from scratch", that proof matters more than one GPU-hour.
Now every checkpoint carries a hash of the starting state, and it survives every stop and resume.

## Lesson 2: the GPU was waiting for the disk

The first session ran at 7,795 tokens per second. On synthetic data the same model and settings did
12,303. The gap was not the GPU. It was random reads from Kaggle's mounted input storage.

The fix was boring: copy the data shards to local disk at the start of each session, which takes 38 seconds.
Throughput went to 10,303 tokens per second, **+32%**, for zero extra cost.

## Lesson 3: the second GPU had been there all along

Kaggle's "T4" machine actually has **two** T4 GPUs. Our first sessions used one. We switched to distributed
data-parallel training: one process per GPU, gradients averaged every step, and the same global batch of
64 × 512 tokens so the recipe does not change.

| Session | GPUs | Tokens/second |
|---|---|---|
| r2 | 1 | 10,750 |
| r3 | 2 | 22,455 (**2.09×**) |

A 2.09× speedup on hardware we already had is the biggest single win of the project. It turned an
~68-GPU-hour plan into one that fits in about two weeks of free quota.

## Lesson 4: a bug that did not matter, and why we fixed it anyway

When resuming, our log printed `RNG restore skipped (TypeError...)` and then, a line later, "RNG restored".
Two contradictory messages. The cause: the saved random-number state was loaded onto the GPU, and PyTorch only
accepts it on the CPU.

It had no effect on this run. Dropout is off, and the data order comes from its own seeded generator. But a
log that lies once will lie again when it matters. We fixed it, added a test that fails without the fix, and
the next session's log said "RNG restored" with no warning.

## Lesson 5: write the pass/fail rules before you train

Every experiment in this project is **pre-registered**. Before a single step runs, we commit a config and a
document that state:

- exactly one thing being changed,
- the numeric gates it must pass,
- a stop rule. For this run: stop if the loss is not finite, or if validation loss rises across two
  consecutive evaluations by more than 0.1.

A script checks the registration before anything launches. This is standard practice in clinical trials and
rare in ML blog posts, and it is the cheapest defence we know against fooling ourselves.

## Where we are

After four sessions the model is at **step 47,371 of 76,900 (61.6%)**, about 1.55 billion tokens seen.

| Step | Validation loss |
|---|---|
| 2,000 | 3.7167 |
| 12,000 | 3.1681 |
| 24,000 | 3.0533 |
| 38,000 | 2.9403 |
| 44,000 | **2.8939** (best so far) |
| 46,000 | 2.9215 |

The curve is still falling. The small bumps, each under 0.03, are evaluation noise and never came close to the
stop rule. Every logged loss has been finite.

Cost so far: **$0**.

## What is next

The weekly quota is spent, so the run pauses until it refreshes. Two more sessions should finish the
remaining ~29,500 steps. Then the final evaluation runs against gates we wrote down on day one, and we will
publish the result whether it passes or not.

The next post covers the more interesting question: **why build a small model at all**, when much bigger ones
already exist?

---

*SHNU-LLM is built by Mashnu AI. Every number in this post comes from the run's own logs.*
