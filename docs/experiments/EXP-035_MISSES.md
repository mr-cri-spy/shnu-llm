# EXP-035: why held-out tool calls miss (G5)

CPU only, no GPU time: scripts/analyze_misses.py run by scripts/kaggle/misses_kernel.py in the private Kaggle
notebook kirancrispy/notebookbed1d2ae50 (inputs: the EXP-035 output of kirancrispy/shnu-gpt-decoding version
25 and the SHNU tokenizer), versions 1 to 3, 2026-12-31. It rebuilds the EXP-030 val split and joins it with
exp035_cases.jsonl (2,167 held-out rows joined, 0 unjoined).

## Call cases: 189 of 824 missed

| Type | n | Example |
|---|---|---|
| Promised, no call | 101 | "Bill $50, 15% tip" → "Sure, I can help with that. Let me calculate the tip for you." |
| Different value | 42 | "fr" where the reference has "French"; category "electronics" where the reference has "" |
| Formatting only | 3 | case or number format |
| Optional argument added | 13 | a unit the reference leaves out |
| Optional argument left out | 10 | |
| Required argument added | 1 | |
| Hand-off (no tool fits) | 16 | "Translate 'Hello, how are you?' into French" |
| Cut off at the token cap | 3 | |

## Glaive no-call cases: 79 missed

70 references are a promise with nothing after it (the model called the tool, e.g. calculate_distance for New
York to Los Angeles); 8 ask the user for details; 1 answers in words.

## Cause

First assistant turns of glaive chats as built: train 4,496 direct calls, 979 promises with nothing after, 37
promises then a user turn, 22 promises then a tool turn, 14,346 other answers; val 748 direct calls, 154
promises with nothing after. The model learned to promise and stop. More data keeps the same share, which fits
G5 staying at 0.77 to 0.82 over five runs.

## What changes

EXP-036 is amended before it runs (docs/experiments/EXP-036.md): drop the promise-only chats from train, and
score the 154 promise-only val cases apart from the no-call gate (reported, old-set number kept). Rough
expectation, not a registered threshold: held-out calls 0.85 to 0.89 if most of the 101 become calls.
