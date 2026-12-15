# EXP-010 session log

One row per Kaggle T4 session. Each session resumes from the previous row's `checkpoint_latest.pt`.
Never resume from a row marked SUPERSEDED.

| Session | Kaggle notebook | Code commit | Steps | tok/s | Result |
|---|---|---|---|---|---|
| s1 | `kirancrispy/shnu-exp010-s1` (2026-12-15 16:10 UTC) | before `572fc25` | 0 → 857 | 7,795 | **SUPERSEDED.** Trial criteria met (loss 9.84 → 4.42, all finite). Restarted because this code did not seed the model init and recorded no start fingerprint, so the run could not prove a random start. 1.0 T4-h used. |
| r1 | `kirancrispy/shnu-exp010-s01`, version 2 ("EXP-010 restart r1 trial 1h @3c90ee1") | `3c90ee1` | 0 → ? | ? | RUNNING (1.0 h trial cap). Checks: tok/s well above 7,795; `provenance.start_state_sha256` in `checkpoint_latest.pt` matches `verify_random_init` for seed 1337. |

## Changes before the restart (commit after `572fc25` on `autonomous/dev`)
- `run_exp010.py` seeds the init with the registered seed (1337); every checkpoint carries
  `provenance.start_state_sha256`, also across wall-clock stops and resumes.
- The kernel copies the shards to local disk first. s1 ran at 7,795 tok/s against 12,303 tok/s
  for the same shape and VRAM on synthetic batches (PILOT-3.2); the gap is random reads from the
  mounted input. At 7,795 tok/s the run would need ~90 T4-h, over the 75 T4-h budget.
- `loss_scale_last: null` in s1 is expected: the scale is logged at evals (every 2,000 steps).
