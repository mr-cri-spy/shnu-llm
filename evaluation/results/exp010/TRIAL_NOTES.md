# EXP-010 trial session (s1): 1.0 h wall, kernel kirancrispy/shnu-exp010-s1, code 4580b80

> **SUPERSEDED. Do not resume from s1.** The run was restarted from step 0 at `3c90ee1` with a seeded,
> fingerprinted init (trial r1 PASS at 10,303 tok/s, then r2). The authoritative session table is
> `docs/experiments/EXP-010_SESSIONS.md`. The RAM preload below (`ShardedTokens(preload=True)`, now the
> runner default) works alongside that log's local-disk copy and applies only to sessions built after it.

Stop-rule checks from the registration: all pass.
- Loss is finite and decreasing. Train loss by step (kernel log): 0 → 9.8418, 100 → 6.8300,
  200 → 5.8541, 300 → 5.3919, 400 → 5.1381, 500 → 4.8294, 600 → 4.7048, 700 → 4.4770, 800 → 4.4249.
- Peak VRAM was 9.56 GB from step 100 on. The session stopped cleanly at step 857 on its time
  budget and wrote `checkpoint_latest.pt`, which the next session resumes from.
- The fp16 loss scale is not yet logged: the first eval is at step 2,000.

Throughput: 7,795.0 tok/s session average, 63% of PILOT-3.2's 12,302.7.
- Rate between log points, from the cumulative averages: steps 100→200 ≈ 6,963 tok/s, and
  steps 700→800 ≈ 8,916 tok/s.
- The rate climbing through the session points to random-window reads from memory-mapped shards
  on Kaggle's network-mounted input warming the page cache, not to GPU limits. This is an
  inference from the trend, not a profile.
- Fix (engineering only; the registered recipe and gates are unchanged): from the next session,
  `ShardedTokens(preload=True)` loads all shards into RAM (about 5 GB). Each session report records
  `data_load_s` and `preloaded`.
- Projection at 7,795 tok/s: about 89.8 T4-h for the remaining steps, above the 75 h PILOT budget.
  Sessions 2+ will show whether preload recovers the pilot rate.
