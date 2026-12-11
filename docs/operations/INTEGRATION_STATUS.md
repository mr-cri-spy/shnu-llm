# SHNU-LLM — Integration Status

Audit date: 2026-12-11 (UTC). Statuses follow the vocabulary in
`CONNECTOR_INVENTORY.md`. Evidence for each read is in `CONNECTIVITY_TESTS.md`.

## Summary

| # | Integration | Interactive session | Scheduled 4-hour cycle | Owner action needed |
|---|---|---|---|---|
| 1 | GitHub | CONNECTED | Clone only (anonymous read; pushes forbidden by its own prompt) | None for reads |
| 2 | Google Drive | CONNECTED (read + write) | **Not attached** | Attach to the routine (read tools) |
| 3 | Google Cloud | AUTHENTICATION REQUIRED | Not attached | Finish Google Compute Engine connector sign-in; decide on billing |
| 4 | Hugging Face | CONNECTED (read + write) | **Not attached** | Attach to the routine (read tools) |
| 5 | Weights & Biases | AUTHENTICATION REQUIRED | Not attached | Add W&B MCP server as a custom connector, or adopt Trackio (see below) |
| 6 | Atlassian (Confluence / Jira) | Confluence read CONNECTED, Confluence write and Jira TEST FAILED | Legacy Rovo connector only, on other routines; not on SHNU cycle | Check site health and connector permissions; remove legacy Rovo connector |
| 7 | Research sources | CONNECTED (Firecrawl, HF Papers) | Not attached | Attach HF + Firecrawl if the cycle should read papers |
| 8 | Monitoring (Grafana, Prometheus, Sentry) | CONNECTED (Grafana write verified; no metrics yet) | Not attached | Nothing until metrics are exported |
| 9 | Training orchestration | No unattended GPU path is connected | Not attached; prompt forbids GPU work | Choose and fund a managed GPU option (see `TRAINING_INFRASTRUCTURE.md`) |
| 10 | Notifications | CONNECTED (chat, Gmail, Slack) | Report goes to its own session only | Optional: route reports to the project channel |

## Per integration

### 1. GitHub — CONNECTED
- Verified: repository metadata read (`mr-cri-spy/shnu-llm`, public, default branch `main`), branch list, tags `v0.1.0` and `v0.2.0`, pull requests (#2 *Add v0.2.1 decoding evaluation artifacts* is open; #1 closed).
- Remote branches: `main`, `recovery/multiplatform`, `v0.2.1-eval`, `v0.3-exp001`.
- CI/CD: zero GitHub Actions workflows. Recommendation: add a CPU-only `pytest` workflow (free on public repos) in a separate, owner-approved PR.
- Write test: **passed** — branch `ops/connector-inventory` pushed and a draft PR opened for these documents; `main` untouched.
- The separate GitHub MCP directory connector shows setup incomplete. It is not required; the platform's GitHub App path already covers reads, branches and PRs.
- Risk: the repository is **public**. Operations documents committed here must not contain account e-mails, internal IDs, tokens or private URLs (see `SECURITY_AND_PERMISSIONS.md`).

### 2. Google Drive — CONNECTED (read)
- Verified: located `MyDrive/SHNU_LLM/` with `checkpoints/`, `datasets/`, `tokenizer/`, `evaluation/`, `runs/shnu_v0.2/`; read `runs/shnu_v0.2/training_status.json`.
- The Drive status file is **stale**: it reports step 6,500 (last update 2026-09-15), while the project record says v0.2 completed 20,000 steps on Kaggle. Kaggle runs cannot write to Drive, so Drive does not hold the final v0.2 weights (`run_out.tar.gz` lives in a Kaggle output).
- Write limitation: this connector can only edit, move or trash files that it created itself. Existing checkpoints are therefore protected from accidental modification by design.
- Write test: **passed** — created folder `MyDrive/SHNU_LLM_OPS_TEST/` and a 73-byte `connectivity_test.txt`, read it back unchanged.

### 3. Google Cloud — AUTHENTICATION REQUIRED
- The official *Google Compute Engine* connector is installed but its sign-in was never completed.
- The `gcloud` CLI exists in the agent sandbox but has no credentialed account. No project ID, billing account or bucket could be verified.
- Nothing was created. Any GCP resource is a paid resource and needs owner approval.

### 4. Hugging Face — CONNECTED
- Verified: identity `Kirancrispy` (free tier, no organizations); OAuth scopes include read/write repos and `jobs`.
- Hub search shows **no** models, datasets or Spaces under the account yet.
- Jobs: `ps` returned zero jobs. Running a Job requires a positive credit balance (pay-as-you-go); this is a spending decision.
- Write test: **passed** — created private model repo `shnu-llm-ops-test`, committed `connectivity_test.txt`, read it back unchanged.
- Note: the OAuth credential carries an expiry; if the scheduled cycle reports HF auth errors, reconnect the connector.

### 5. Weights & Biases — AUTHENTICATION REQUIRED
- W&B is not in the agent connector directory; no W&B tools are loaded.
- Path A (official): add W&B's MCP server as a custom connector with a W&B API key scoped to a dedicated `shnu-llm` project.
- Path B (recommended for the current budget): **Trackio** — open-source, W&B-compatible logging API that stores runs in a Hugging Face dataset and serves a dashboard from a free Space. It is reachable through the already-connected Hugging Face connector, so no new credential is needed.
- Training code currently logs to the Drive status JSON only (`src/shnu_llm/status.py`); neither W&B nor Trackio is wired in.

### 6. Atlassian — Confluence read CONNECTED, Confluence write and Jira TEST FAILED
- Confluence: CQL search succeeded; a personal space and a *Software Development* space exist. The only SHNU pages belong to **SHNU Voice Lab**, a separate project.
- Jira: every call (three JQL searches and a project listing, on the new connector, plus a project listing on the legacy connector) returned 404, mostly `Site temporarily unavailable`. Likely causes: the Jira product on the site is inactive/suspended, or the site is degraded. Check the site in Atlassian administration.
- Confluence write: creating a private test page in the personal space was refused (`permission_denied` on the new connector, `404` on the legacy connector), although the site lists Confluence as read-write. Likely cause: the connector grant lacks write scope, or space permissions. Re-authorize the new connector and re-test.
- Legacy *Atlassian Rovo* connector still answers but uses the `/v1` endpoint, which Atlassian removes on 2027-03-01. Remove it once nothing depends on it; the new official connector already covers the same site.

### 7. Research sources — CONNECTED
- arXiv-indexed search via Firecrawl research tools: verified (returned arXiv records).
- Hugging Face Papers via `hf://papers`: verified.
- Semantic Scholar: no connector; public API usable via web fetch.
- Papers with Code: retired by its operator in July 2025 (reported by secondary sources); use Hugging Face Papers instead.
- Optional: the *alphaXiv* connector (full-text arXiv search) is in the directory and not installed.

### 8. Monitoring — CONNECTED (nothing to monitor yet)
- Grafana Cloud: identity verified (Admin in the stack's main org); 13 datasources including hosted Prometheus, Loki, Tempo. A PromQL query executed; `up` has no series — no exporter is sending data.
- Grafana write test: **passed** — created dashboard folder `SHNU-LLM` and one annotation tagged `ops-connectivity-test`, read the annotation back.
- Sentry: identity verified; organization `mashnu-ai` exists with **0 projects**.
- Next step only when training or inference runs on a host that can export metrics (see `TRAINING_INFRASTRUCTURE.md`).

### 9. Training orchestration — no unattended GPU path
- Colab: no automation API. Kaggle: no connector; owner-operated through the web UI.
- Hugging Face Jobs and Google Cloud are the two managed options reachable by the agent. Both cost money; neither has been started.

### 10. Notifications — CONNECTED
- Agent project channel: default destination for reports.
- Gmail: read verified. Slack: read verified (workspace has one public channel, `#all-mashnu-ai`).
- No sends were made during the audit.

## The four-hour scheduled cycle

Routine: *SHNU-LLM — Autonomous Research & Engineering Cycle*, cron `20 */4 * * *` (UTC), schedule **unchanged** by this audit; no duplicate routine was created.

Findings:
1. **The routine has no connectors attached** (its connector list is empty). It can only clone the public repository anonymously. It cannot read Drive, Hugging Face, Grafana, Sentry, Confluence or research sources.
2. Its own prompt forbids every remote write (no push, PR, release, Hub upload or cloud storage) and any GPU work. Reads are therefore the only useful additions.
3. Because it runs with nobody present, any connector tool that is set to "ask before use" would stop the run at that call.

Recommended change (the schedule stays as is). The routine-management API can change a routine's name, schedule, enabled state and prompt, but **has no field for attaching connectors**, so the agent cannot make this change. The owner does it in the app's Routines page:
- Open the routine *SHNU-LLM — Autonomous Research & Engineering Cycle* and attach: Google Drive, Hugging Face, Grafana Cloud, Sentry, Atlassian (new connector), Firecrawl.
- In each connector's tool permissions, set the *read* tools used by the cycle to always allow, and leave every write/delete tool on ask or off.
- Do not attach Gmail or Slack to the cycle; it reports through its own session.
