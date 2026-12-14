#!/usr/bin/env python3
"""Check dataset licences against Hugging Face dataset-card metadata (read-only, no download).

For each dataset the project uses or plans to use, record the Hub revision, last-modified date
and the card's `license` field, and compare with what the project's docs declare. Exit 1 on any
mismatch, so this can gate data ingestion (SFT, EXP-009) and weight publishing.

This checks *declared metadata*, not the legal status of every record. It is not legal advice.

  HF_HOME=<scratch> python -I scripts/check_dataset_licences.py --out docs/data_licences.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys

DATASETS = [
    {"repo": "Salesforce/wikitext", "use": "v0.2.0 pretraining; v0.2.1 fine-tune (wikitext-103-raw-v1)",
     "expected": ["cc-by-sa-3.0", "gfdl"]},
    {"repo": "HuggingFaceFW/fineweb-edu", "use": "EXP-001 (run); EXP-009 (registered, not run)",
     "expected": ["odc-by"]},
    {"repo": "OpenAssistant/oasst1", "use": "SFT candidate (docs/SFT_PLAN.md)",
     "expected": ["apache-2.0"]},
    {"repo": "databricks/databricks-dolly-15k", "use": "SFT candidate (docs/SFT_PLAN.md)",
     "expected": ["cc-by-sa-3.0"]},
]


def normalize(lic) -> list:
    if lic is None:
        return []
    if isinstance(lic, str):
        lic = [lic]
    return sorted(str(x).strip().lower() for x in lic)


def _card_licence(info):
    cd = getattr(info, "card_data", None)
    if cd is None:
        return []
    return normalize(cd.get("license") if hasattr(cd, "get") else getattr(cd, "license", None))


def check(info_fn, datasets=DATASETS) -> list:
    """``info_fn(repo)`` returns an object with ``sha``, ``last_modified``, ``card_data``."""
    rows = []
    for d in datasets:
        info = info_fn(d["repo"])
        card = _card_licence(info)
        rows.append({"repo": d["repo"], "use": d["use"], "revision": info.sha,
                     "last_modified": str(info.last_modified), "card_licence": card,
                     "expected": sorted(d["expected"]), "match": card == sorted(d["expected"])})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi
    api = HfApi()
    rows = check(lambda r: api.dataset_info(r))
    out = {"checked_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "method": "huggingface_hub.HfApi().dataset_info(repo).card_data['license'] (declared metadata)",
           "datasets": rows}
    json.dump(out, open(a.out, "w"), indent=2)
    for r in rows:
        print(f"{'OK  ' if r['match'] else 'DIFF'} {r['repo']:35s} {','.join(r['card_licence']) or '-':22s} rev {r['revision'][:12]}")
    return 0 if all(r["match"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
