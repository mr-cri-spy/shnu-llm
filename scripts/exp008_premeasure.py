#!/usr/bin/env python3
"""EXP-008 section 3: required pre-run measurement (CPU, report-only).

Rebuilds the v0.2.0 record set with the *same code path* as `scripts/prepare_data.py`
(`acquire("wikitext103")` -> `clean_records(min_chars=64)`), then applies the EXP-008
treatment `dedup_paragraphs(min_chars=40)` and reports how much it would remove.

Dedup over ALL records is an upper bound on the train-only treatment (the duplicates within
any subset are a subset of the duplicates within the whole set), so 0 removed here proves the
experiment VOID per docs/experiments/EXP-008.md section 3, without needing the v0.2.0 tokenizer.

  HF_HOME=<scratch dir> python -I scripts/exp008_premeasure.py --out evaluation/results/exp008/premeasure.json
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from shnu_llm import data as S  # noqa: E402  (clean_text, clean_records, dedup_paragraphs)

MIN_CHARS_V020 = 64          # prepare_data.py default used for v0.2.0 (docs/DATASET.md)
MIN_CHARS_EXP008 = 40        # configs/exp008.json train.dedup_paragraphs_min_chars


def _prepare_data_module():
    spec = importlib.util.spec_from_file_location("prepare_data", os.path.join(ROOT, "scripts", "prepare_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(raw_docs, min_chars_records=MIN_CHARS_V020, min_chars_dedup=MIN_CHARS_EXP008, examples=5):
    """Pure function (unit-tested): pipeline stats + dedup stats + a few duplicate examples."""
    records, clean_stats = S.clean_records(raw_docs, min_chars=min_chars_records)
    multi_par = sum(1 for r in records if "\n\n" in S.clean_text(r))
    kept, dstats = S.dedup_paragraphs(records, min_chars=min_chars_dedup)
    # duplicate examples: stripped paragraphs >= min_chars that occur more than once
    counts = collections.Counter()
    for r in records:
        for p in S.clean_text(r).split("\n\n"):
            s = p.strip()
            if len(s) >= min_chars_dedup:
                counts[s] += 1
    dups = [(s, c) for s, c in counts.items() if c > 1]
    dups.sort(key=lambda sc: (-sc[1], sc[0]))
    rec_chars = sum(len(r) for r in records)
    return {
        "clean_records_stats": clean_stats,
        "records_after_clean": len(records),
        "record_chars_after_clean": rec_chars,
        "records_with_multiple_paragraphs": multi_par,
        "dedup_paragraphs_stats": dstats,
        "records_after_dedup": len(kept),
        "distinct_duplicated_paragraphs": len(dups),
        "duplicate_examples": [{"count": c, "chars": len(s), "text": s[:160]} for s, c in dups[:examples]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from huggingface_hub import HfApi
    rev = HfApi().dataset_info("Salesforce/wikitext").sha
    pd = _prepare_data_module()
    raw_docs, prov = pd.acquire("wikitext103", None)          # identical to the v0.2.0 prepare step
    raw_sha = hashlib.sha256("".join(raw_docs).encode("utf-8")).hexdigest()
    res = measure(raw_docs)
    d = res["dedup_paragraphs_stats"]
    removed = d["removed_dup_paragraphs"]
    out_frac = round(d["removed_dup_chars"] / max(1, d["chars_in"]), 8)
    out = {
        "experiment": "EXP-008",
        "measurement": "registration section 3 (pre-run, report-only)",
        "measured_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {**prov, "hf_revision_sha_at_measurement": rev},
        "raw_records": len(raw_docs),
        "raw_text_sha256": raw_sha,
        "scope": "all records (train+val); upper bound on the train-only treatment",
        **res,
        "removed_char_fraction_upper_bound": out_frac,
        "void_per_registration": removed == 0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("raw_records", "records_after_clean", "records_with_multiple_paragraphs",
                                          "dedup_paragraphs_stats", "distinct_duplicated_paragraphs")}, indent=2))
    print("removed paragraphs:", removed)


if __name__ == "__main__":
    main()
