# SHNU-LLM — Connectivity Tests

Run: 2026-12-11, 15:40–16:15 UTC, from an interactive agent session.
Section 1: harmless reads (15:40–16:15 UTC). Section 3: write tests in
dedicated test locations created only for this purpose (15:49–15:55 UTC),
after owner go-ahead. Nothing shared, nothing deleted, no existing file touched.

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
| 6b | Jira | JQL search (3×), project listing on both connectors | `404 Site temporarily unavailable` / `404 Not Found` | TEST FAILED |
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

## 3. Write tests (performed 2026-12-11)

| Integration | Test location (created for this test) | Test | Read-back | Status |
|---|---|---|---|---|
| GitHub | branch `ops/connector-inventory` + draft PR | push one commit (these docs) | branch and PR visible via REST | PASS |
| Google Drive | folder `SHNU_LLM_OPS_TEST/` in My Drive | create `connectivity_test.txt` (73 bytes) | content identical | PASS |
| Hugging Face | **private** model repo `shnu-llm-ops-test` | commit `connectivity_test.txt` | content identical | PASS |
| Grafana Cloud | dashboard folder `SHNU-LLM`; annotation tagged `ops-connectivity-test` | create folder + annotation | annotation returned by tag query | PASS |
| Confluence | private page under the personal space | create page | — | **TEST FAILED** (`permission_denied`; legacy connector `404`) |
| Jira | — | not attempted (reads fail) | — | NOT RUN |
| Sentry | — | not attempted (no project needed yet) | — | NOT RUN |

Clean-up: the agent deletes nothing. The owner may remove the Drive test folder,
the HF test repo and the Grafana annotation at any time; they hold no data.
