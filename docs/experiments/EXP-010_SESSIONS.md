# EXP-010 session log

One row per Kaggle T4 session. Each session resumes from the previous row's `checkpoint_latest.pt`.
Never resume from a row marked SUPERSEDED.

| Session | Kaggle notebook | Code commit | Steps | tok/s | Result |
|---|---|---|---|---|---|
| s1 | `kirancrispy/shnu-exp010-s1` (2026-12-15 16:10 UTC) | before `572fc25` | 0 → 857 | 7,795 | **SUPERSEDED.** Trial criteria met (loss 9.84 → 4.42, all finite). Restarted because this code did not seed the model init and recorded no start fingerprint, so the run could not prove a random start. 1.0 T4-h used. |
| r1 | `kirancrispy/shnu-exp010-s01` v2 | `3c90ee1` | 0 → 1,133 | 10,303 | **Trial PASS.** Loss 9.82 → 4.11, all finite; shards copied locally in 38 s; +32% vs s1. At 10,303 tok/s the full run is ≈ 68 T4-h (budget 75). 1.0 T4-h. |
| r2 | `kirancrispy/shnu-exp010-r2` v1 | `3c90ee1` | 1,133 → 13,830 | 10,750 | **PASS (wall stop, as planned).** Val loss 3.7167 → 3.4664 → 3.3271 → 3.2553 → 3.2382 → 3.1681 at steps 2k–12k (falling at every eval); all logged losses finite; loss scale 262,144 at the end; 416,055,296 tokens; 38,708.7 s wall. Stop rule not triggered. |
| r3 | `kirancrispy/shnu-exp010-r3` v1 (2026-12-16 07:38 UTC) | `051e54e` | 13,830 → 40,352 | 22,455 | **PASS (wall stop, as planned).** First DDP session: `world_size` 2, 2.09× r2's tok/s (10,750). Val loss 3.1306 → 3.1322 → 3.0843 → 3.0816 → 3.0568 → 3.0533 → 3.0330 → 3.0305 → 2.9819 → 2.9991 → 2.9673 → 2.9907 → 2.9403 → 2.9538 at steps 14k–40k (small rises at 16k, 32k, 36k and 40k, each < 0.03; stop rule not triggered); last eval train 2.9574 / val 2.9538; all logged losses finite; loss scale 262,144 at the end; 869,072,896 tokens; 38,709.2 s wall. Logged the known RNG-restore warning (no effect, see below). 52.5% of 76,900 steps done. |
| r4 | `kirancrispy/shnu-exp010-r4` v1 (2026-12-16 18:30 UTC) | `19d2948` | 40,352 → 47,371 | 21,290 | **PASS (3.0 h wall stop, as planned).** `world_size` 2; log says "RNG restored" with no warning, so the RNG-restore fix works on Kaggle. Val loss 2.9328 → 2.8939 → 2.9215 at steps 42k–46k (one rise of 0.028 at 46k; stop rule not triggered); last eval train 2.8796 / val 2.9215; best val so far 2.8939 (44k); all logged losses finite; loss scale 262,144 at the end; 229,998,592 tokens; 10,810.3 s wall. tok/s 5% below r3 (22,455). 61.6% of 76,900 steps done; 29,529 steps left. |

## Next sessions (planned 2026-12-16 21:40 UTC)
At r4's rate (7,019 steps in 10,803 s of training, 0.65 steps/s) the remaining 29,529 steps need about 12.6 h, an estimate from r4's numbers. Plan: r5 after the 2026-12-19 quota refresh with a 10.75 h cap (about 25k steps), then a short r6 to reach 76,900, then `scripts/eval_exp010.py`.

## Changes before the restart (commit after `572fc25` on `autonomous/dev`)
- `run_exp010.py` seeds the init with the registered seed (1337); every checkpoint carries
  `provenance.start_state_sha256`, also across wall-clock stops and resumes.
- The kernel copies the shards to local disk first. s1 ran at 7,795 tok/s against 12,303 tok/s
  for the same shape and VRAM on synthetic batches (PILOT-3.2); the gap is random reads from the
  mounted input. At 7,795 tok/s the run would need ~90 T4-h, over the 75 T4-h budget.
- `loss_scale_last: null` in s1 is expected: the scale is logged at evals (every 2,000 steps).

## Who launches the next session (2026-12-15 22:20 UTC)
From **r3** on, sessions are launched by the cloud session `session_01VU6n8xrZRZTyq1PFapvf66`, at the
owner's request. Before every push it checks on Kaggle that the next notebook slug
(`kirancrispy/shnu-exp010-rN`) does not already exist, so two launchers can never run the same step range.
If another launcher takes over, note it here first.

## Both T4s from r3 on (engineering change; recipe and gates unchanged)
Every session's `nvidia-smi` shows two Tesla T4s (Kaggle's "GPU T4 x2"); r1 and r2 trained on GPU 0
only. From r3 the kernel launches one process per GPU with `torch.distributed.run`. `train()` wraps
the model in DDP and each rank runs `grad_accum_steps / 2` = 2 micro-batches of 16, so the global
batch stays at the registered 64 × 512 tokens per optimizer step, with gradients averaged once per
step. Each rank samples its own data stream (seed + start_step + 1,000,003·rank). Like a resume, this
changes which windows are drawn, not the recipe. Only rank 0 evaluates and writes checkpoints, with
the same state-dict keys, so the r2 checkpoint resumes unchanged. Expected effect: roughly 1.8× the
tokens per quota hour, measured in r3's session report (`world_size`, `tokens_per_second`).
Tests: `tests/test_ddp_train.py` (two gloo processes: identical weights on both ranks, single writer,
`torchrun` stop and resume).

## Resume RNG warning in r2 (found 2026-12-16; fixed after r3 was pinned)
r2 logged `RNG restore skipped (TypeError('RNG state must be a torch.ByteTensor'))`, then printed
"RNG restored" anyway. Cause: `load_checkpoint(..., map_location="cuda")` moves the saved CUDA RNG
states to the GPU, and `torch.cuda.set_rng_state_all` accepts only CPU ByteTensors. **No effect on
EXP-010:** dropout is 0 and training batches come from a generator seeded from `seed + start_step`
(+ rank), not from the global RNG. Fixed in `training._restore_rng` (states copied to CPU; the log
now says "RNG NOT restored" when it fails); `tests/test_rng_restore.py` fails without the fix.
r3 runs pinned `051e54e` and is unaffected; later sessions may use the fixed commit.
