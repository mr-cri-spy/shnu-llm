# Pretraining with less compute: what to adopt, in what order

Research note, 2026-12-15. Goal: more model quality per free T4-hour for SHNU and the next model
built on its pipeline. Sources are cited; "expected" numbers are the sources' claims at their scale,
not SHNU measurements.

## Constraints that decide the ranking
- Hardware: one Kaggle/Colab **T4** (16 GB, no fast bfloat16, no FlashAttention-2), sessions of a few
  hours, about 30 free GPU-hours a week (approximate).
- Measured throughput: 12,466.9 tok/s at 34M on a T4, fp32 (`docs/GPU_QUEUE.md`).
- Rules: from scratch only (no pretrained weights, so no distillation from an existing LLM), no paid
  compute without the owner's approval.

## Ranked options
| # | Technique | Expected effect (source) | Cost to adopt | Status in repo |
|---|---|---|---|---|
| 1 | **Muon optimizer** on hidden weight matrices | ~2× compute efficiency vs AdamW at compute-optimal training (Liu et al. 2025, arXiv:2502.16982) | Small: pure PyTorch, ~5 % step overhead estimated for v0.2 shapes | **Built** (`src/shnu_llm/optim.py`, opt-in); measured by EXP-014 |
| 2 | **WSD learning-rate schedule** | Matches cosine at a fixed budget, and the stable phase does not need the final step count, so a run can be extended or cut and decayed from any checkpoint (Wen et al. 2024, arXiv:2410.05192; Hägele et al. 2024, arXiv:2405.18392) | Tiny | **Built** (`lr_schedule="wsd"`, opt-in) |
| 3 | **Better data per token**: FineWeb-Edu-class filtered web text | Same tokens, higher quality (FineWeb-Edu was built for this); EXP-001 recorded a FineWeb-Edu gain only as a distribution-confounded secondary finding | CPU tokenization session | Data path built (PR #11, `docs/DATA_PIPELINE.md`) |
| 4 | **Mixed precision fp16 + `torch.compile`** on T4 | Throughput, not sample efficiency. Note: EXP-006 measured fp32 faster than the documented AMP figures, so this must be measured, not assumed | Small | PILOT-3.2 measures fp16/bf16/fp32 |
| 5 | **Right-size the model to the budget** | Compute-optimal is roughly 20 tokens per parameter (Hoffmann et al. 2022); an undertrained 125M can lose to a well-trained 70M | None | PILOT-3.2 decision rule R1-R3 |
| 6 | Hyperparameter transfer (muP) from 34M to 70M/125M | Tune once small, reuse at scale; muP also works with Muon (Essential AI, "Muon, muP, and the compute-time tradeoff") | Medium | Not started; only worth it after EXP-014 |

## Considered and not recommended now
- **Multi-token prediction**: the paper that popularised it (Gloeckle et al. 2024) reports it helping
  large models and hurting small ones; SHNU is small.
- **Distillation** from a pretrained teacher: breaks the from-scratch rule.
- **FlashAttention-2**: not supported on the T4 (sm_75). PyTorch's `scaled_dot_product_attention`,
  which `model.py` already uses, picks the memory-efficient kernel instead.

## Recommended order
1. PILOT-3.2 (throughput, under 1 T4-hour; being handled separately).
2. EXP-014 (Muon vs AdamW at 34M, about 2.9 T4-hours). If it passes, Muon + WSD become the default
   proposal for the Phase-3 pre-registration.
3. Tokenize FineWeb-Edu into shards (CPU session, no GPU quota).
4. Phase-3 run on the model size the pilot recommends. (Update 2026-12-17: that run is EXP-010, 125M with
   AdamW, already under way; if EXP-014 passes, Muon + WSD apply to runs after it.)

Taken together, items 1-3 aim to make the scale run fit the free budget: if Muon's paper-scale
gain held even partly (say 1.3-1.5×), a run estimated at about 75 T4-hours would need roughly 50-58.
That is a projection to be checked by EXP-014, not a result.
