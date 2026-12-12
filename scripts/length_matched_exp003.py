#!/usr/bin/env python3
"""Post-hoc, length-matched re-analysis of EXP-003 generations (no model run).

Not a registered experiment: an analysis of saved outputs to test the length confound
noted in docs/experiments/EXP-003_RESULTS.md. Rule (fixed before computing):
for each prompt i and setting s, k = min(#words of v0.2.0 S0 text_i, #words of model text_i);
truncate the text to its first k words and score content_word_rep. Report the mean over prompts
for EXP-001 and v0.2.0 at every setting, plus v0.2.0 S0 truncated the same way as reference.
"""
import json
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import content_repetition_metrics as crm

d = os.path.join(ROOT, "evaluation/results/exp003")
R = {l: {x["id"]: x["texts"] for x in json.load(open(os.path.join(d, f"exp003_{l}.json")))["results"]}
     for l in ("v0.2.0", "EXP-001")}
words = lambda t: re.findall(r"\S+", t)
ref = R["v0.2.0"]["S0"]
out = {}
for sid in ("S0", "S1", "S2", "S3", "S4"):
    row = {}
    for l in ("v0.2.0", "EXP-001"):
        model_s, ref_s, ks = [], [], []
        for t_ref, t in zip(ref, R[l][sid]):
            k = min(len(words(t_ref)), len(words(t)))
            ks.append(k)
            model_s.append(crm(" ".join(words(t)[:k]))["content_word_rep"])
            ref_s.append(crm(" ".join(words(t_ref)[:k]))["content_word_rep"])
        n = len(model_s)
        row[l] = {"content_word_rep": round(sum(model_s) / n, 4),
                  "v0.2.0_S0_same_length": round(sum(ref_s) / n, 4),
                  "mean_words": round(sum(ks) / n, 1)}
    out[sid] = row
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(d, "length_matched.json"), "w"), indent=2)
