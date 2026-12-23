# EXP-015 results: distilling the 125M into a 34M student

**Verdict: FAIL (G3).** Distillation made the student better at predicting text on both test sets,
but its greedy output repeats slightly more than the control's, and the registered guardrail
allows at most +0.01.

Run: Kaggle notebook `kirancrispy/shnu-exp015-distill` version 2 (script version 386942758), GPU T4 x2,
commit `ab43280`, 2026-12-23. Tests `tests/test_exp015.py`: 5 passed on Kaggle before training.
Teacher: EXP-010 `checkpoint_latest.pt`, step 76,900, sha256 `3c90b2f0…93ce24`.

| | Arm A (CE only) | Arm B (0.5 CE + 0.5 KL) | Teacher (125M) |
|---|---|---|---|
| Steps / tokens | 3,000 / 98.3M | 3,000 / 98.3M | – |
| Final val loss (CE, nats) | 3.7529 | 3.6451 | – |
| FineWeb-Edu val BPB (400 windows) | 1.385449 | **1.346157** | 1.020989 |
| WikiText-103 val BPB (400 windows) | 1.690172 | **1.632504** | 1.232835 |
| Greedy `mean_repeated_ngram_frac` | 0.6521 | 0.6819 | – |
| EOS-banned `content_word_rep` | 0.7358 | 0.7877 | – |
| `distinct_2` (EOS banned) | 0.305 | 0.2844 | – |
| Throughput (2 x T4, DDP) | 65,059 tok/s | 29,230 tok/s | – |
| Train time | 1,511 s | 3,363 s | – |

| Gate | Rule | Result |
|---|---|---|
| G0 | both arms at step 3,000, losses and loss scales finite | pass |
| G1 | BPB(B) <= BPB(A) - 0.01 on FineWeb-Edu | pass (-0.0393) |
| G2 | WikiText-103 BPB(B) <= BPB(A) | pass (-0.0577) |
| G3 | repetition(B) <= repetition(A) + 0.01 | **fail (+0.0298)** |
| PASS | all four | **FAIL** |

## Reading (section 6 of the registration)
"G1 passes, G3 fails: the student copies the teacher's repetition; report it and do not ship."
- Distillation cut FineWeb-Edu BPB by 2.8% and WikiText-103 BPB by 3.4% at the same token count,
  larger than the registered margin, with one seed per arm.
- The teacher itself fails EXP-010's repetition gates (greedy repeated-n-gram fraction 0.4791), so the
  extra repetition in arm B is consistent with copying it. Both 34M students loop badly at 3 tokens per
  parameter (0.65 and 0.68), so neither is shippable on repetition alone.
- Compute: 1 h 28 min of session time on T4 x2 for both arms and the eval, well under the 5-hour
  estimate (arm B cost 2.2x arm A per token, as estimated).

## Next
Repetition, not prediction quality, is now the blocker for both the 125M base and its students. An
unlikelihood fine-tune of the 125M (the EXP-006 recipe that fixed v0.2.1) comes first; a repetition-fixed
teacher can then be distilled again. Each needs its own registration.
