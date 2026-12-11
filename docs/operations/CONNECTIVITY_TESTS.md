# SHNU-LLM — Connectivity Tests

Run: 2026-12-11, 15:40–16:15 UTC, from an interactive agent session.
Only harmless read calls were made. **No write test was performed**: no
designated test location exists yet (proposals in section 3).

## 1. Read tests

| # | Integration | Test (harmless read) | Result | Status |
|---|---|---|---|---|
| 1 | GitHub | Read repo metadata, branches, tags, PRs, workflows for `mr-cri-spy/shnu-llm`; shallow clone | Public repo, default `main` @ `e69ed2a`; 4 branches; tags v0.1.0, v0.2.0; PR #2 open; 0 workflows | CONNECTED |
| 1b | GitHub MCP connector | Connector list | setup incomplete | AUTHENTICATION REQUIRED |
| 2 | Google Drive | Search `SHNU_LLM` tree; read `runs/shnu_v0.2/training_status.json` | Folders + 4 checkpoints (~407 MB each), `run.tar.gz` (~744 MB), tokenizer, datasets; status JSON: step 6,500, last update 2026-09-15 | CONNECTED |
| 3 | Google Cloud | Connector list; `gcloud auth list` | Compute Engine connector setup incomplete; CLI has no credentialed account | AUTHENTICATION REQUIRED |
| 4 | Hugging Face | `whoami`; Hub search for owner's models/datasets/Spaces; `jobs ps` | Authenticated user, free tier; 0 repos; 0 jobs | CONNECTED |
| 5 | Weights & Biases | Tool search; connector directory | No connector, no tools | AUTHENTICATION REQUIRED |
| 6a | Confluence | CQL search (spaces + pages mentioning SHNU) | 2 spaces; SHNU Voice Lab pages only | CONNECTED |
| 6b | Jira | JQL search (twice) | `404 Site temporarily unavailable` | TEST FAILED |
| 6c | Atlassian Rovo (legacy) | `atlassianUserInfo` | Active account; endpoint flagged deprecated (removal 2027-03-01) | CONNECTED (deprecated) |
| 7a | arXiv via Firecrawl research | Paper search: resumable small-LM pretraining on preemptible GPUs | 3 ranked arXiv results | CONNECTED |
| 7b | Hugging Face Papers | `hf://papers` search | 3 results | CONNECTED |
| 7c | Semantic Scholar | — | no connector | NOT AVAILABLE |
| 7d | Papers with Code | Web search | service retired July 2025 (secondary sources) | NOT AVAILABLE |
| 8a | Grafana Cloud | `user_info`; list datasources | Admin in main org; 13 datasources | CONNECTED |
| 8b | Prometheus (Grafana-hosted) | PromQL `count(up)` | Query ran; no series (no exporter yet) | CONNECTED (empty) |
| 8c | Sentry | `whoami`; list orgs; list projects | 1 org, 0 projects | CONNECTED |
| 9a | Colab | — | no automation API | NOT AVAILABLE |
| 9b | Kaggle | — | no connector / token in agent | NOT AVAILABLE |
| 9c | HF Jobs | `jobs ps` | 0 jobs; running needs credits | CONNECTED (launch = spending decision) |
| 10a | Gmail | List labels | labels returned | CONNECTED |
| 10b | Slack | Channel search | 1 public channel | CONNECTED |
| — | Scheduled 4-hour cycle | Read routine definition | Enabled, cron `20 */4 * * *` UTC, **0 connectors attached**, local-only prompt | Connectors NOT ATTACHED |

## 2. Re-test procedure

Run these after any owner sign-in or permission change; record date, result and status here.

1. GitHub: read repo metadata and branch list.
2. Drive: search `SHNU_LLM`, read `training_status.json`.
3. Google Cloud: list projects / zones visible to the connector (read only).
4. Hugging Face: `whoami`, `jobs ps`.
5. W&B: list projects (after the custom connector is added).
6. Atlassian: one CQL search and one JQL search.
7. Grafana: `user_info`, one PromQL query. Sentry: list projects.
8. From the scheduled cycle itself: one read per attached connector, reported in its cycle report, to prove unattended access works without an approval prompt.

## 3. Proposed write-test locations (owner to confirm before any write)

| Integration | Proposed test location | Test | Clean-up |
|---|---|---|---|
| Google Drive | new folder `SHNU_LLM_OPS_TEST/` | create a 1-line text file, read it back | owner may delete later; agent never deletes |
| Hugging Face | private repo `shnu-llm-ops-test` | upload a 1-line file | keep private |
| Confluence | child page `SHNU-LLM Ops Test` in personal space | create, read back | — |
| Jira | after Jira passes reads: one issue in a designated project | create, read back | — |
| Grafana | folder `SHNU-LLM` | one annotation | — |
| GitHub | branch `ops/connectivity-test` | push one commit, no PR | owner deletes branch |
