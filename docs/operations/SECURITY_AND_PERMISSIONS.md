# SHNU-LLM — Security and Permissions

Audit date: 2026-12-11 (UTC).

## 1. Principles

1. **Least privilege.** Each integration gets the smallest scope that does the job; the scheduled cycle gets read-only tools.
2. **No secrets in artifacts.** No API key, token, password, OAuth code or signed URL is ever written to the repository, a log, a report, a notebook output or a status file. Credentials live only in the connector store, Kaggle/Colab secrets, HF/GCP secret managers.
3. **The repository is public.** Operations documents here name services and roles, never account e-mails, internal object IDs (Drive folder IDs, routine IDs, cloud IDs) or private URLs. Those are kept in a private, non-repository note.
4. **Owner approval gates** for every irreversible, external or paid action (below).
5. **Artifacts are append-only.** Never delete or overwrite historical checkpoints, datasets, tokenizer files, evaluation results or released tags.

## 2. Credential inventory (where each credential lives)

| Integration | Credential type | Stored in | Who can rotate |
|---|---|---|---|
| GitHub | GitHub App installation + user OAuth link | Agent platform | Owner (GitHub settings → Applications) |
| Google Drive / Gmail | Google OAuth (per connector) | Agent platform connector store | Owner (Google account → Security → third-party access) |
| Google Cloud | *not yet issued* — recommend a dedicated service account | GCP Secret Manager / connector | Owner |
| Hugging Face | HF OAuth (scopes: read/write repos, jobs) | Agent platform | Owner (HF settings → Connected apps) |
| W&B | *not yet issued* — API key | Custom connector config only | Owner |
| Atlassian | Atlassian OAuth (new connector) + legacy v1 connector | Agent platform | Owner |
| Grafana Cloud / Sentry / Slack | OAuth | Agent platform | Owner |
| Kaggle | API token (owner's machine / Kaggle secrets only) | Not in the agent | Owner |

## 3. Recommended least-privilege setup

| Integration | Recommended scope |
|---|---|
| GitHub | Keep the App limited to the SHNU repositories that need it. Protect `main`: require PR, block force-push and deletion, protect tags `v*`. |
| Google Drive | Read for the scheduled cycle. Writes only into a new ops folder (proposed `SHNU_LLM_OPS_TEST/` for tests). The connector cannot modify files it did not create, which protects existing checkpoints. |
| Google Cloud | One dedicated project (`shnu-llm-training`), a service account with only `Compute Instance Admin (v1)` on that project + `Storage Object Creator/Viewer` on one bucket; **no Owner/Editor**. Budget alert at a fixed monthly cap before any GPU is created. Object versioning or retention lock on the checkpoint bucket. |
| Hugging Face | If a dedicated fine-grained token is ever created for jobs: write access to the single checkpoint repo only, plus Jobs. Checkpoint repo **private**. |
| W&B / Trackio | One project, `shnu-llm`; private. Key scoped to that entity. |
| Atlassian | Use the new official connector; remove the legacy `/v1` Rovo connector before 2027-03-01. Agent writes only under a designated SHNU-LLM page tree / project. |
| Grafana | Writes only to a `SHNU-LLM` folder; no datasource or user/role changes by the agent. |
| Sentry | One project; DSNs are secrets for runtime config, never committed. |
| Gmail / Slack | Agent may report to the owner only; no external recipients. Not attached to the scheduled cycle. |

## 4. Unattended (scheduled) cycle permissions

- Attach connectors in the app's Routines page (the routine API cannot attach them). Use **read** tools only: Drive (search/metadata/read), Hugging Face (whoami, hf_fs, jobs ps/logs/inspect), Grafana (read/query), Sentry (find/search/get), Atlassian (search/read), Firecrawl research search.
- Set those read tools to *always allow* so an approval prompt cannot stall a four-hour run; leave all write, delete, share, send and job-run tools on *ask* (or disabled) for the cycle.
- The cycle's prompt already forbids pushes, PRs, releases, uploads and GPU work; keep that.

## 5. Actions that always need the owner

| Action | Why |
|---|---|
| Any paid resource: GPU job, VM, bucket, subscription, credit purchase | Spending |
| Push to the public repo, open/merge a PR, create a tag or release | Public, hard to undo |
| Creating a public Hub repo / Space, or making any artifact public | Publication |
| Starting GPU training | Project rule |
| Changing connector permissions or routine schedules | Security posture |
| Deleting anything | Artifacts are append-only |
| OAuth sign-ins and consent screens | Only the owner can grant access |

## 6. Findings from this audit

- No credentials were found in the repository tree on `main` (no `.env`, keys or tokens were present in the files reviewed). A full secret scan across all branches and history is recommended (`gitleaks` or GitHub secret scanning, free for public repos).
- `main` branch protection status was not checked (requires an admin settings read the audit did not perform).
- The legacy Atlassian `/v1` connector is a deprecation risk, not a security fault.
- Hugging Face OAuth credentials carry an expiry; reconnect if the cycle reports HF authentication errors.
