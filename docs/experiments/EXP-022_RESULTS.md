# EXP-022 — Handoff: results

**Verdict: STOPPED AT G0 (data check), before any training. No model was trained; no gate G1–G6 was measured.**
Registration: `EXP-022.md` / `configs/exp022.json` (unchanged). This file freezes the registration.

## Run
- Kaggle notebook `kirancrispy/shnu-gpt-decoding`, version 7, free GPU (T4 x2, one used), 2026-12-24.
- Code: `exp022/handoff` at `fa71e9800dbe8e1848595a12f752cfee1910e569`, kernel `scripts/kaggle/exp022_kernel.py`.
- Wall time 151 s. GPU time spent on training: none.
- Steps that passed: EXP-022/021/018/016 tests (32 passed); BFCL v4 files matched the registered sha256;
  inputs found by sha256 (`exp016_sft.pt` from `shnu gpt`, tokenizer from `shnu-llm-v02`, FineWeb-Edu shards).
- Stop: `prepare_sft_exp022.py` exit 4, `ToolACE keep rate 0.567824 < 0.6: stop`.

## ToolACE conversion (from `sft_exp022/stats.json`)
`Team-ACE/ToolACE` `data.json`, revision `6bda777c88d21e5a204703c1ee45597a8fa4f734`,
sha256 `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`, Apache-2.0.

| Status | Rows |
|---|---|
| ok (whole conversation converted) | 6,362 |
| cut (kept up to a multi-call or unparsed turn) | 51 |
| nothing_kept (the first answer was a multi-call or did not parse) | 4,110 |
| no_tools (tool list not found or not valid JSON) | 766 |
| empty | 5 |
| not_english | 6 |
| **English rows / converted / keep rate** | **11,294 / 6,413 / 0.568** |

## Why (checked after the stop; not a gate)
`nothing_kept` does not say whether a first answer had several calls (dropped by design: single-call turns
only, §8) or failed to parse. A read of two ~30 KB windows of `data.json` through the Hub (offsets 18 MB and
32 MB) found 15 call turns: 11 single calls, 4 with several calls in one turn (2–5+ calls). The first 40 KB of the
file had one multi-call turn, at the end of a conversation. So parallel calls are common in ToolACE, and the
0.6 bar, set before anyone counted them, measured the single-call design rather than the converter. Unparsed
calls were not seen in the sample, but the stop status cannot rule them out.

## What this means
- Nothing about SHNU GPT was learned: G1–G6 are unmeasured, and `exp016_sft.pt` and the EXP-010 base were
  only read.
- The registered rule did its job: it stopped before 2.5 GPU-hours were spent on a data mix nobody had counted.
- Next (separate registration): the same experiment with a data check that counts calls the converter cannot
  parse, separately from parallel calls dropped by design, and a floor on converted ToolACE rows.
