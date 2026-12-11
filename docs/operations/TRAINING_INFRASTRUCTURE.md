# SHNU-LLM — Training Infrastructure

Audit date: 2026-12-11 (UTC). Model: SHNU-LLM, decoder-only Transformer,
33,890,816 parameters (8 layers, 8 heads, d_model 512, context 512, vocab 16,000).

## 1. Current workflow (as found)

| Stage | Where | Durable state |
|---|---|---|
| Code | GitHub `mr-cri-spy/shnu-llm` (`main` at `e69ed2a`) | git |
| Data prep / tokenizer | Colab → Drive `SHNU_LLM/datasets`, `SHNU_LLM/tokenizer` | Drive |
| v0.1 / early v0.2 training | Colab free T4, `scripts/colab_launch.py` | Drive `SHNU_LLM/checkpoints` |
| v0.2 completion (steps → 20,000) | Kaggle free T4, `scripts/kaggle_launch.py` | private Kaggle datasets / notebook outputs |
| EXP-001 (v0.3, verdict FAIL) | Kaggle free T4 | private Kaggle datasets |
| Status side-car | `runs/<run>/training_status.json` (`src/shnu_llm/status.py`) | Drive (Colab runs only) |

Resume engineering already in the codebase (verified by reading `docs/RECOVERY.md`
and `docs/MULTI_PLATFORM_TRAINING.md`): atomic checkpoint writes, auto-discovery of
the newest valid checkpoint, architecture/dataset/tokenizer hash checks, fail-closed
pre-flight gates (no silent CPU fallback, no silent fresh start).

## 2. Answers to the investigation questions

| Question | Answer | Evidence |
|---|---|---|
| Can training logs be read remotely? | **Partly.** Drive status JSON and `runs/*/step_*.txt` notes are readable through the Drive connector. Kaggle logs are not reachable. | Drive read |
| Can checkpoints be discovered and validated? | **Discovered: yes** (Drive lists `checkpoint_best.pt`, `checkpoint_latest.pt`, `checkpoint_step_005000.pt`, `checkpoint_step_006000.pt`, each ≈ 407 MB, plus `run.tar.gz` ≈ 744 MB). **Validated: not remotely** — hashing a 407 MB file needs a download into a compute environment; not done. | Drive search |
| Can dataset versions be identified? | **Yes** — `datasets/wikitext103_metadata.json` (hashes, token counts) and the `.npy` streams are on Drive; EXP-001 data is pinned to a Hub revision in the repo config. | Drive search, project record |
| Can training jobs be started and monitored? | **Not unattended today.** Colab and Kaggle need the owner in a browser. HF Jobs could start/monitor jobs via the connector but need credits. | HF `jobs ps` |
| Are GPU resources available? | Free T4 on Colab/Kaggle (owner-operated). No paid GPU is provisioned. | — |
| Can jobs recover from interruptions? | **Yes, by design** (checkpoint every 500 steps, `scripts/resume.py`, fail-closed). Recovery currently needs a human to relaunch. | repo docs |
| Is storage persistent? | Drive: yes. Kaggle datasets: yes (private). Colab/Kaggle local disk: no. | repo docs |

Gap: the authoritative final v0.2 weights live in a Kaggle output, while Drive's
status file still says step 6,500. There is no single durable store that both
platforms write to.

## 3. Target architecture — persistent, managed, unattended

```
                 ┌──────────────── Owner approval gate ────────────────┐
                 │  experiment spec + budget cap + launch "go"         │
                 └──────────────────────────┬──────────────────────────┘
                                            │
  GitHub (code, tagged commit) ──► Launcher (ops agent or owner CLI)
                                            │  submits job with timeout + cost cap
                                            ▼
                        Managed GPU job (spot / per-minute billing)
                        image: pinned CUDA + PyTorch, repo at tagged commit
                                            │
         ┌──────────────────────────────────┼───────────────────────────────┐
         ▼                                  ▼                               ▼
  Checkpoint store (private)        Metrics / experiment log         Heartbeat + alerts
  every 500 steps, atomic,          (Trackio or W&B: loss, ppl,      (job state; Grafana alert
  sha256 manifest, never pruned     tokens/s, GPU mem)               or chat report on stall)
  below keep_last=2 + best/latest
         │
         ▼
  Ops agent (4-hour cycle, read-only): reads manifest + metrics + job state,
  validates newest checkpoint hash, reports; relaunch requires owner approval
```

Single source of truth: one **private Hugging Face model repository**
(e.g. `Kirancrispy/shnu-llm-checkpoints`) or one **GCS bucket**. Every platform
(Colab, Kaggle, HF Jobs, GCP) writes checkpoints + a `manifest.json`
(step, sha256, bytes, git commit, config hash) there. Drive stays as the archive
for v0.1/v0.2 history and is never deleted.

## 4. Options compared

Prices are list prices read from the providers' pages on 2026-12-11; spot prices
move. Estimate basis: a 20,000-step run ≈ 655M tokens ≈ 20–22 h on one T4
(measured 8,833 tok/s plus overhead, from `docs/FREE_GPU_OPTIONS.md`).

| Option | Unattended | Persistent ckpt | Agent can launch/monitor | Est. cost per 20k-step run | Effort |
|---|---|---|---|---|---|
| Kaggle free T4 (current) | No (12 h cap, browser) | Kaggle datasets | No | $0 | Already built |
| Colab free T4 | No | Drive | No | $0 | Already built |
| **HF Jobs, T4-small** ($0.40/h) | Yes (timeout up to job limit; resume across jobs) | Private HF repo | **Yes, via connected HF connector** | ≈ $8–9 (estimate) | Low: one launcher script + HF upload in checkpoint hook |
| HF Jobs, L4 ($0.80/h) | Yes | Private HF repo | Yes | likely similar total if ≈2× faster (not measured) | Low |
| GCP Compute Engine spot T4 (GPU $0.35/h on-demand list, spot 60–91% off, VM extra) | Yes, with preemption | GCS bucket | Only after GCP connector + service account | likely lowest per hour; VM, disk and egress extra (not quoted) | Medium: image, startup script, preemption handling, billing alerts |
| Vertex AI custom training | Yes | GCS | After GCP setup | higher than raw Compute Engine | Medium–high |

Recommendation (cost-first, matches current budget rules):
1. **Keep Kaggle/Colab free tiers for all experiments now.** Add one change that costs nothing: make every launcher also upload each checkpoint + manifest to a private HF repo, so state is unified and the 4-hour cycle can read it.
2. **When an unattended run is approved, use HF Jobs (T4-small)** — it is already reachable by the agent, billed per minute, supports timeouts, and needs no new cloud account. Hard cap: per-job `--timeout`, a pre-agreed credit amount, and owner "go" per launch.
3. Move to GCP spot GPUs only if runs grow past ~$50/month on HF Jobs, because the GCP setup cost (service account, image, preemption handling, billing alerts) only pays back at higher volume.

## 5. Monitoring plan

- Training loop: log loss/val/ppl/tokens-per-second/GPU memory to Trackio (or W&B) every eval interval; keep the Drive/HF status JSON as the crash-safe side-car.
- Prometheus/Grafana: only for long-lived hosts (GCP VM or an inference service). Short HF Jobs don't need an exporter; the 4-hour cycle reads job state and the manifest instead.
- Sentry: attach to the future inference service (Inference Foundation branch), not to training.

## 6. Guardrails (unchanged project rules)

- No GPU training without the owner's explicit approval of the spec, the budget and the launch.
- Never change architecture, tokenizer, dataset or hyperparameters during an operated run.
- Never delete historical checkpoints, datasets or Kaggle/Drive artifacts; never edit a released `.pt`.
- Report unmeasured values as NOT MEASURED.
