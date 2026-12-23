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
| r5 | `kirancrispy/shnu-exp010-r5` v1 (2026-12-22 21:38 UTC) | `19d2948` | 47,371 → 73,787 | ~22,400 | **PASS (10.75 h wall stop, as planned).** `world_size` 2, "RNG restored". Val loss 2.8922 → 2.8715 → 2.8535 → 2.8725 → 2.8632 → 2.8313 → 2.8197 → 2.8332 → 2.7787 → 2.8099 → 2.8029 → 2.7923 → 2.7751 at steps 48k–72k (rises under 0.04; stop rule not triggered); session_047371-073787.json, rc 0. |
| r6 | `kirancrispy/shnu-exp010-r6` v1 (2026-12-23, after r5) | `19d2948` | 73,787 → 76,900 | ~22,400 | **PASS (finished).** Resumed from r5's `checkpoint_latest.pt` ("RNG restored"). Val loss 2.7686 → 2.7783 at 74k–76k; final val loss 2.751988 at 76,900; all logged losses finite. EXP-010 training complete. Checkpoint sha256 `3c90b2f0…93ce24`. |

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

## Launch commands for r5, r6 and the gate eval (prepared 2026-12-23)
**Update 2026-12-23 15:00 UTC: superseded.** r5 and r6 ran (rows above), launched from the owner's
browser by Copy & Edit of the previous session notebook, same commit `19d2948`, `WALL_HOURS` 10.75.
The gate eval ran on T4 x2 (`kirancrispy/shnu-exp010-eval` v2): **FAIL on G2 and G3**, see
`EXP-010_RESULTS.md`. The text below is kept as the plan that was written before.

**State.** r4 ended at step 47,371 on 2026-12-16. No session has run since: r5 was planned for after
the 2026-12-19 quota refresh, but the launcher session (`session_01VU6n8x…`, see above) has been idle
since 2026-12-17 01:34 UTC. Whoever launches r5 records it here first, per the rule above.

**Code pin.** Training code: r4's commit `19d2948d1bfacce34d2ab0304293a1364dc2e1ce`. No file on the
training path changed after it (`src/shnu_llm/{training,model,shards,utils}.py`,
`scripts/run_exp010.py`, `configs/exp010.json`, `configs/scale_125m.json`; checked with
`git log 19d2948..HEAD -- <files>`). `make_kernel_dir.py` reads the kernel wrapper from the local
checkout, so build from a checkout at or after `c409f9a`, which has the input guard: the kernel now stops if two different
EXP-010 checkpoints are mounted (for example r3 still attached next to r4), and logs the previous
session's `end_step` before training.

**r5** (10.75 h cap; at r4's 0.65 steps/s about 25,000 steps, to roughly 72,500; estimate):
```
kaggle kernels status kirancrispy/shnu-exp010-r5    # must be "not found": never two launchers
python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/exp010_kernel.py \
    --commit 19d2948d1bfacce34d2ab0304293a1364dc2e1ce --owner kirancrispy --slug shnu-exp010-r5 \
    --out /tmp/r5 --kernel-source kirancrispy/shnu-fineweb-prep \
    --kernel-source kirancrispy/shnu-exp010-r4 --set WALL_HOURS=10.75
kaggle kernels push -p /tmp/r5
```
In its first minutes the log must show `resuming after session_040352-047371.json: end_step 47371`
and `GPUs: 2`. If it shows anything else, stop it.

**r6** (after r5 finishes): the same commands with `--slug shnu-exp010-r6`,
`--kernel-source kirancrispy/shnu-exp010-r5` in place of r4, and `--set WALL_HOURS=3.0`. The runner
stops by itself at step 76,900 (`finished: true` in the session JSON), so a cap longer than needed
costs nothing. r5 and r6 together are about 12.6 T4-hours, from r4's rate. That fits in one week of
free quota (about 30 h, an approximate figure).

**Gate eval** (CPU kernel, no GPU quota). `scripts/kaggle/eval_exp010_kernel.py` runs
`scripts/eval_exp010.py` on the final checkpoint. It finds the v0.2.1 baseline and the tokenizer by
the sha256 values in `configs/exp010.json`. It refuses any checkpoint whose step is not 76,900,
because G0 would otherwise record a FAIL for an unfinished run.
```
python scripts/kaggle/make_kernel_dir.py --kernel scripts/kaggle/eval_exp010_kernel.py --cpu-only \
    --commit c409f9ab490a8e88363d6b3df13cad2b8b5d53b5 --owner kirancrispy \
    --slug shnu-exp010-eval --out /tmp/eval --kernel-source kirancrispy/shnu-exp010-r6 \
    --kernel-source kirancrispy/shnu-fineweb-prep --kernel-source kirancrispy/shnu-exp006-ul-finetune \
    --dataset kirancrispy/shnu-llm-v02
kaggle kernels push -p /tmp/eval
kaggle kernels output kirancrispy/shnu-exp010-eval -p evaluation/results/exp010/
```
Measured cost on CPU: one 125M forward pass over a 512-token window took 0.498 s on 4 threads in a
cloud container, so the 400 G1 windows take about 3.3 min. v0.2.1 and the 8-prompt generation
checks add a few minutes more.
