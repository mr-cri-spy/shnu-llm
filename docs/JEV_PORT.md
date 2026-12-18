# Components ported from JEV Genesis

JEV Genesis (Kiran's separate from-scratch LLM pipeline, last commit `af89bd7`, 2026-10-27) and
SHNU-LLM overlapped: same ~34M shape, separate code. This branch moves into SHNU the two JEV
pieces SHNU did not already have. Everything else JEV had is already covered here.

## Ported

| Piece | Module | What it adds |
|---|---|---|
| Start-weights fingerprint | `src/shnu_llm/provenance.py`, wired into `training.train` | Every checkpoint now carries `provenance.start_state_sha256`: the hash of the run's step-0 weights, kept unchanged on resume. `verify_random_init(cfg, hash)` rebuilds `set_seed(cfg.seed); ShnuLM(cfg)` and checks the match, which proves a run began from SHNU's own random init. A fine-tune from earlier weights correctly does not match. Older checkpoints simply have no `provenance` key. |
| Checkpoint mirror + private Kaggle uploader | `src/shnu_llm/checkpoint_mirror.py` | A background thread copies each complete `checkpoint_*.pt` to durable storage while training runs (staged, hashed, fsynced, listed in `MANIFEST.json` and `SHA256SUMS`). Step checkpoints are never overwritten or deleted, even after the run prunes them. Optionally pushes the folder as versions of a **private** Kaggle dataset. Never raises into training. |

Hardening added during the port: if the Kaggle dataset slug already exists, the uploader refuses
to version it unless `allow_existing=True`. The uploader cannot check an existing dataset's
visibility, so it will not upload checkpoints into a dataset that might be public.

## Not ported (SHNU already has it)

KV-cache decoding, BPB evaluation, contiguous no-leakage train/val split and dedup, dataset licence
checks, checkpoint validation and bundles (`checkpoint_safety.py`), Kaggle preflight, local server.

## Tests

`tests/test_provenance.py` (5) and `tests/test_checkpoint_mirror.py` (8), CPU only. The uploader is
tested against a stand-in `kaggle` command; it has not yet run against real Kaggle.

## Use

From the pretraining launcher (checks persistence before any data download or training step):

```bash
python scripts/train.py --config configs/t4.json \
    --persist-dir /kaggle/working/persist \
    --persist-kaggle-dataset kirancrispy/<new-private-slug>   # optional
```

On Colab, point `--persist-dir` at a mounted Drive folder and leave out the Kaggle flag. The final
report (`evaluation/final_report.json`) lists the persisted checkpoints and the upload result.
Verified end to end on CPU (40-step smoke run): the persisted `checkpoint_latest.pt` matched
`SHA256SUMS`, and its start-weights hash passed `verify_random_init`.

From Python:

```python
from shnu_llm.checkpoint_mirror import CheckpointMirror, KaggleDatasetUploader

uploader = KaggleDatasetUploader("kirancrispy/<new-private-slug>")   # optional
assert uploader.preflight() is None
mirror = CheckpointMirror(f"{cfg.out_dir}/checkpoints", "/kaggle/working/persist", uploader).open()
mirror.start()
try:
    train(model, datasets, cfg, device)
finally:
    mirror.stop()   # final copy + upload
```

## Merge into autonomous/dev (2026-12-15)

- `save_checkpoint` now carries both the fp16 scaler state and the provenance. Provenance is also
  passed on the `max_wall_seconds` stop; without it, a run resumed across Kaggle sessions lost its
  fingerprint after the first stop (`test_time_budget_stop_and_resume_keep_fingerprint`).
- `scripts/run_exp010.py` seeded nothing before `ShnuLM(cfg)`, so EXP-010's step-0 weights were
  not reproducible from its registered seed (1337) and could not be verified. It now calls
  `set_seed(cfg.seed)` first. Made before any EXP-010 result exists; `configs/exp010.json` and
  the gates are unchanged. `test_runner_smoke_stop_and_resume` now checks `verify_random_init`.
