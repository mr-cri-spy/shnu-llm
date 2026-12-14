# Dataset licences: verified record

Checked 2026-12-14 against each dataset's Hugging Face card metadata, with no data downloaded
for this check. Command: `HF_HOME=<scratch> python -I scripts/check_dataset_licences.py --out docs/data_licences.json`
(exit 0 = every declared licence matches what the project's docs say). Machine-readable record:
`docs/data_licences.json`.

This records **declared metadata** at a pinned revision. It is not legal advice, and it does not
cover the terms of every individual record. Re-run the script before ingesting a new revision and
before publishing weights.

| Dataset (HF repo) | Used for | Card licence | Revision (last modified) |
|---|---|---|---|
| `Salesforce/wikitext` (wikitext-103-raw-v1) | v0.2.0 pretraining, v0.2.1 fine-tune | `cc-by-sa-3.0`, `gfdl` | `b08601e0…` (2024-01-04) |
| `HuggingFaceFW/fineweb-edu` | EXP-001 (run), EXP-009 (registered) | `odc-by` | `87f09149…` (2025-07-11) |
| `OpenAssistant/oasst1` | SFT candidate | `apache-2.0` | `fdf72ae0…` (2023-05-02) |
| `databricks/databricks-dolly-15k` | SFT candidate | `cc-by-sa-3.0` | `bdd27f4d…` (2023-06-30) |

## Findings that matter for publishing weights (owner decision 5.2)
1. **WikiText-103 is dual-licensed in the card metadata: CC BY-SA 3.0 and GFDL.** The repo
   previously said only "CC BY-SA 3.0". Using it under CC BY-SA 3.0 is consistent with that
   metadata, which is what `docs/MODEL_CARD_v0.2.1.md` declares.
2. **The WikiText card contradicts itself.** Its prose "Licensing Information" section says
   "CC BY-SA 4.0", while its metadata says `cc-by-sa-3.0` and `gfdl`. Nothing here resolves
   that. If it matters for a release, take legal advice.
3. **FineWeb-Edu has an extra condition.** Its card says use "is also subject to CommonCrawl's
   Terms of Use", in addition to ODC-By 1.0. This affects EXP-009 and any future web-data mix.
4. **Dolly-15k is share-alike.** CC BY-SA 3.0 permits commercial use but carries share-alike
   obligations. oasst1 is Apache-2.0.
5. The WikiText repo's last commit (`b08601e0…`) is dated 2024-01-04, before the v0.2.0 data
   preparation. The raw text fetched at this revision hashes to v0.2.0's pinned dataset hash prefix
   (`docs/experiments/EXP-008_RESULTS.md`): v0.2.0's raw input is byte-identical to the text at this revision.
