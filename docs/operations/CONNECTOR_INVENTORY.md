# SHNU-LLM — Connector Inventory

Audit date: 2026-12-11 (UTC). Owner: project maintainer.
Scope: every service the SHNU-LLM operations agent (interactive sessions and the
four-hour scheduled cycle) needs to read from or write to.

Status vocabulary (used in every operations document):

| Status | Meaning |
|---|---|
| CONNECTED | An authenticated, harmless read call succeeded during this audit. |
| AUTHENTICATION REQUIRED | An official integration exists but the owner has not completed sign-in / setup. |
| NOT AVAILABLE | No official connector or API path exists for the agent runtime. |
| TEST FAILED | The integration is authenticated but the verification read returned an error. |

A status is only recorded after a real call. Nothing here is assumed.

## Inventory

| # | Integration | Mechanism | Vendor / endpoint | Auth | Status |
|---|---|---|---|---|---|
| 1 | GitHub (code, branches, PRs) | Agent-platform GitHub App + `git` / GitHub REST | github.com, `api.github.com` | GitHub App installation, OAuth-linked | **CONNECTED** (read + write verified: branch push and draft PR for these docs) |
| 1b | GitHub MCP connector (separate) | Directory connector | GitHub | OAuth | AUTHENTICATION REQUIRED (setup incomplete; not needed while the App path works) |
| 1c | GitHub Actions CI/CD | GitHub REST | `api.github.com` | same as 1 | CONNECTED (no workflows exist yet) |
| 2 | Google Drive (datasets, checkpoints, logs) | Official Google Drive connector | Google Drive API | Google OAuth | **CONNECTED** (read + write verified in test folder) |
| 3 | Google Cloud (compute, storage, jobs) | Official Google Compute Engine connector; `gcloud` CLI | Google Cloud APIs | Google OAuth / service account | **AUTHENTICATION REQUIRED** |
| 3b | Google Cloud BigQuery | Official connector (directory) | BigQuery | Google OAuth | NOT INSTALLED (not needed for SHNU) |
| 4 | Hugging Face (models, datasets, papers, docs, Jobs) | Official Hugging Face connector | huggingface.co | HF OAuth | **CONNECTED** (read + write verified in private test repo) |
| 5 | Weights & Biases | Official W&B MCP server (not in the connector directory) | wandb.ai | W&B API key via custom connector | **AUTHENTICATION REQUIRED** |
| 6a | Atlassian — Confluence | Official Atlassian connector (v2 endpoint) | Atlassian Cloud | Atlassian OAuth | **CONNECTED** (read); write **TEST FAILED** (permission denied) |
| 6b | Atlassian — Jira | Official Atlassian connector (v2 endpoint) | Atlassian Cloud | Atlassian OAuth | **TEST FAILED** ("Site temporarily unavailable" on every call, both connectors) |
| 6c | Atlassian Rovo (legacy) | Older connector on the `/v1` endpoint | Atlassian Cloud | Atlassian OAuth | CONNECTED, **deprecated — endpoint removed 2027-03-01** |
| 7a | arXiv / research paper search | Firecrawl research search (connected); alphaXiv connector (directory, not installed) | arXiv and indexed corpora | Firecrawl account | **CONNECTED** (via Firecrawl) |
| 7b | Hugging Face Papers | Hugging Face connector (`hf://papers`) | huggingface.co/papers | HF OAuth | **CONNECTED** |
| 7c | Semantic Scholar | No connector; public web API only | api.semanticscholar.org | none / free key | NOT AVAILABLE as connector (web fetch only) |
| 7d | Papers with Code | Service retired by its operator in July 2025; benchmark data migrated toward Hugging Face | — | — | **NOT AVAILABLE** (use HF Papers) |
| 8a | Grafana Cloud | Official Grafana Cloud connector | hosted Grafana stack | Grafana OAuth | **CONNECTED** (read + write verified: folder + annotation) |
| 8b | Prometheus | Grafana Cloud hosted Prometheus datasource (no separate connector) | Grafana Cloud Mimir | via 8a | **CONNECTED** (no SHNU metrics ingested yet) |
| 8c | Sentry | Official Sentry connector | sentry.io (US region) | Sentry OAuth | **CONNECTED** (organization exists, 0 projects) |
| 9a | Google Colab | No API for unattended runs | colab.research.google.com | browser session | **NOT AVAILABLE** for automation |
| 9b | Kaggle Notebooks | No connector; Kaggle CLI needs an API token | kaggle.com | Kaggle API token | **NOT AVAILABLE** (owner-operated) |
| 9c | Hugging Face Jobs | Hugging Face connector (`hf_jobs`) | huggingface.co | HF OAuth (`jobs` scope) | CONNECTED (list works); **running a job is a spending decision** (needs credit balance) |
| 9d | Google Cloud GPU (Compute Engine / Vertex AI) | see 3 | Google Cloud | see 3 | AUTHENTICATION REQUIRED + billing decision |
| 10a | Gmail (reports) | Official Gmail connector | Gmail API | Google OAuth | **CONNECTED** (read) |
| 10b | Slack (alerts) | Official Slack connector | Slack | Slack OAuth | **CONNECTED** (read) |
| 10c | Agent chat / project channel | Built into the agent platform | — | — | CONNECTED (default report destination) |
| 10d | Grafana alerting contact points | Grafana Cloud connector | — | via 8a | CONNECTED (no contact points configured for SHNU) |

## Read / write capabilities per integration

| Integration | Reads available | Writes available | Writes allowed for SHNU ops |
|---|---|---|---|
| GitHub | repo contents, branches, tags, PRs, workflow runs | branch push, PR create/update, comments | Branch + draft PR only, with owner approval per change. Never push to `main`, never rewrite history, never retag releases. |
| Google Drive | search, metadata, read text/JSON, download | create file/folder; edit/move/trash **only files the connector itself created** | New files in a dedicated ops folder only. Never trash or overwrite checkpoints, datasets, tokenizer files. |
| Hugging Face | whoami, Hub search, repo files, papers, docs, job list/logs | create repo, upload files, run/cancel Jobs | None until owner approves a private repo or a Job budget. |
| Confluence | search, read pages | create/update pages, comments | Only under an owner-designated SHNU-LLM page tree. |
| Jira | JQL search, read issues | create/edit/transition issues | Only in an owner-designated project. |
| Grafana / Prometheus | dashboards, datasources, PromQL/LogQL, alerts | dashboards, annotations, alert rules, silences | Dashboards/annotations in a `SHNU-LLM` folder after metrics exist. |
| Sentry | orgs, projects, issues, events | create project/DSN, alert rules | One `shnu-llm` project when inference code needs error tracking. |
| Gmail / Slack | read | send / post | Reports only to the owner; no external recipients. |

## Not yet used by any SHNU artifact

- No SHNU-LLM model or dataset repository exists on the Hugging Face Hub.
- No Prometheus series, Grafana dashboard or Sentry project exists for SHNU-LLM.
- No Confluence space or Jira project is dedicated to SHNU-LLM (the Confluence site holds a separate *SHNU Voice Lab* page tree, which is a different project and must not be mixed with SHNU-LLM).
- No GitHub Actions workflow exists in `shnu-llm`.

See `INTEGRATION_STATUS.md` for per-integration evidence and next steps.
