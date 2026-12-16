# FalloutAssist operations and coding-assistant SOP

Reviewed against this checkout on **2026-10-20**. Read the
[application README](README.md) for architecture and the source map. This SOP
describes how to operate and change the app; it does not attest to the revision,
credentials or settings running on a remote server.

## 1. Establish the target before doing work

1. Confirm the requested environment. The current development target is local
   `http://127.0.0.1:8012`. Historical "old 8010" references are not proof of
   which code owns that port now.
2. Run `git status --short` and inspect the relevant diff. This checkout contains
   modified and untracked implementation files. Preserve unrelated work and
   include required new files when preparing a deployment.
3. Read `falloutassist_next/config.py`, then inspect the running command, working
   directory, interpreter and live UI settings. Do not print `.env`, access
   tokens, session keys or authorization query strings into logs or chat.
4. Record the requested outcome and the current publication mode. A manual
   preview is the default validation path for a suggestion change.

Root `app.py` forwards to `langchain-falloutassist/falloutassist_next/web.py`.
`legacy_app.py` and the root legacy modules remain separate reference code.
Running root `app.py` does not select the legacy implementation.

## 2. Fresh local setup

Use Python 3.11 or 3.12. The following PowerShell commands start at the repository
root and apply to a fresh setup. Reuse an existing project `.venv` when appropriate.

```powershell
Set-Location .\langchain-falloutassist
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

Edit `.env` locally. Set a long random `SESSION_SECRET`, select
`DATABASE_BACKEND=postgres` and supply `DATABASE_URL` for an existing database
whose application account has the required schema/read/write privileges. SQLite
requires explicit `DATABASE_BACKEND=sqlite`; it is not automatic failover.
Keep `SESSION_COOKIE_SECURE=false` for local HTTP and use secure cookies with
the intended HTTPS deployment.

The dashboard has no FalloutAssist account login. Anyone who can reach its listener
can use dashboard and administrative controls. Keep local runs bound to loopback;
restrict server runs to a trusted network gateway or firewall. `SESSION_SECRET` is
still required for CSRF browser state and encrypted integration settings. It
is not a FalloutAssist user password.

## 3. Start, verify and restart local 8012

From `langchain-falloutassist/`, start the API in the foreground:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8012 --workers 1 --access-log
```

In another terminal, check reachability:

```powershell
(Invoke-WebRequest -Uri 'http://127.0.0.1:8012/' -UseBasicParsing -TimeoutSec 15).StatusCode
```

HTTP 200 proves the page is served, not that Jira, Azure, MCP or live Jira lookup work. Open the
dashboard and verify the model display, connections and publishing banner. Use a manual
preview of an authorized issue to validate the required integration. A raw API
request without a session can correctly return 401.

To restart, stop only the identified API process, preferably with Ctrl+C in its
foreground terminal, then run the same command. Do not kill every Python process,
change the target to a remote server, or start another listener as a workaround.
For a hidden/background launcher, use an absolute executable path, the application
working directory and captured stdout/stderr. A successful process-launch command
alone is not a successful startup; check the log and HTTP response.

If privileged process inspection is available, identify the listener with:

```powershell
Get-NetTCPConnection -LocalPort 8012 -State Listen | Select-Object LocalAddress,LocalPort,OwningProcess
```

Do not infer the app is stopped from an access-denied result. The root `.venv`
previously caused a `ModuleNotFoundError: langchain_chroma` during launch; use
`langchain-falloutassist/.venv` consistently.

When launched with this session's existing file redirection, logs are in repository
`tmp/falloutassist-8012.out.log` and `tmp/falloutassist-8012.err.log`. Logging paths
are launcher configuration, not an automatic application feature.

## 4. Configure connections and Jira scope

Configure Jira REST, chat/embedding models and optional Atlassian MCP V2 search
under Configurations. MCP uses its site/cloud ID, token owner's email and scoped
API token. The Rovo agent/A2A integration and its connection screen are removed.

Preview the historical JQL before ingestion. Use resolved/closed SAC Order Fallout
history; cancellation or an outcome-only note does not establish a confirmed repair.
Preview the saved inflow JQL separately. The live related-ticket check queries open
SAC work by exact identifiers and is separate from both saved ingestion filters.

Identifiers come from `customfield_10860` (MSISDN), `customfield_13566` (BAN-CAN),
and `customfield_18164` (Salesforce order), with explicitly labelled description
fallbacks and an explicit order number. Do not infer customer segment from these
identifiers or add them to semantic failure text.

## 5. Daily operations and publishing boundaries

1. Check the live publishing banner, Jira scope, scheduler and latest ingestion.
2. Search a ticket key for an asynchronous FalloutAssist review. It uses local
   history and optional MCP, and checks related open Jira tickets in parallel.
3. Inspect the failed step/error, business context, resolution source, source IDs,
   prerequisites, warnings and related-ticket statuses before acting.
4. A ticket-key search or scan can post when publishing is enabled and dry-run is
   off. Plain-text history searches, `/api/preview`, and knowledge jobs are read-only.
5. Low/Medium/High results follow the existing review-comment policy. Unsupported
   actions are suppressed; a review notice may still be posted.

There is one FalloutAssist result and normal suggestion comment per review. No
separate agent proposal, loading message or delayed synthesis update is produced.
Keep the 8012 marker, publication audit, feedback and update/deduplication behavior.

### Scheduler

History refresh uses minutes; inflow review uses seconds with a minimum of 30.
Zero disables a task. Scans enqueue work rather than blocking on a complete review.
Queue wait, Jira response time and load affect the actual review cadence.

### Knowledge writer (Synapt), replacing the 8010-index hourly sync

`falloutassist_next/knowledge_writer.py` sends resolved tickets to Synapt without
reading the 8010 index. `ticket_index.py` rebuilds the same per-comment records from
Jira with the 8010 ingest code copied verbatim (`falloutassist_next/legacy8010/`;
`tests/test_legacy8010_parity.py` fails if it drifts from the repository-root
`ingest.py`, `textclean.py` and `watable.py`). Documents are rendered by
`synapt_export`, so they match what the old sync sent, byte for byte.

1. Set `KNOWLEDGE_INGEST_JQL` in the host `.env` to the 8010 `workaround_finder.ingest_jql`
   (falls back to `JIRA_INGEST_JQL`).
2. Import what the old sync already sent, so it is not sent again:
   `python -m falloutassist_next.knowledge_writer --import-manifest data/synapt_sync/manifest.json`
3. Keep the old cut-off: `python -m falloutassist_next.knowledge_writer --dry-run --since 2026-12-11T18:40:00+00:00`
   (the first run reads the whole JQL into `ticket_index`). Check `--status`: `queued`
   should be only tickets the old sync had not sent yet.
4. Stop the old timer (`systemctl --user disable --now falloutassist-synapt-sync.timer`), then set
   `knowledge_writer_mode` to `push`. The worker runs it every `knowledge_writer_interval_minutes`;
   on a host without the worker, run `python -m falloutassist_next.knowledge_writer` from a timer.
5. History: `--backfill --limit 500` queues older tickets at priority 1; new tickets always go first.

**Two Synapt providers.** Set both IDs under Connections → Synapt context providers. The page checks an
ID with Synapt before saving it. An empty ID sends nothing to that provider.

- *Resolved tickets*: expire `synapt_ticket_ttl_days` after the ticket was resolved (0 = never).
  Synapt fixes the expiry when a document is sent, so set this **before** switching to push.
- *SOPs*: every uploaded document is sent in parts of up to 900 characters, always with `has_ttl=false`.
  To replace an SOP, delete it and upload the new file. Synapt keeps the old copy; searches ignore it.

Changing an ID sends the newest text of every document again to the new provider. While
`SYNAPT_PROVIDER_ID` is still in `.env`, ticket searches read that provider as well; remove it to retire
the original one. The first run after this upgrade reads the whole Jira query again, to learn when
each ticket was resolved.

**Cleaning.** `synapt_clean.py` removes phone numbers, Jira mentions, @names, UUIDs and the names of
known staff before a document is queued. Anything that may still be a person's name is held, not
sent. An admin reviews it under Overview → Synapt documents → Held for review. Rules cannot recognise
a customer's name in plain prose. After changing a rule, raise `CLEAN_VERSION`: waiting documents
are cleaned again, and none cleaned by older rules is sent.

**Where is a ticket?** Enter its key under Overview → Synapt documents to see each step, from reading
Jira to `trident_ingest_status`. Traces never contain document text. With `langfuse_enabled`, each
document version is also copied to Langfuse as `synapt-ingest KEY vN`; if Langfuse is down, ingest
carries on and the copy is retried on the next run.

Edited fixes are sent as `KEY.vN.md` (Synapt cannot update or delete). Ops raises alerts for
dead or rejected documents, send errors, a queue older than 24 h and unconfirmed ingest jobs.

## 6. Downstream knowledge-agent procedure

Generate and copy a named FalloutAssist API key. Submit
`POST /api/knowledge/jobs` with `{"issue_key":"SAC-12345"}` and the Bearer key.
Poll the returned `status_url`. The current package has schema version `2.0` and
only `proposals.falloutassist`, with citations, confidence, review requirement,
retrieval-route details and live related tickets in `context_summary`.

Jobs do not publish Jira comments or execute fixes. `ready` does not mean approved
for execution. Preserve prerequisites, source quotations and operational warnings
when consuming the package. Caller-controlled historical keys for an independent
synthesis are removed; non-empty legacy `source_keys` are rejected.

The upgrade adapter reads old job IDs and resumes queued work through the current
workflow only. Stored credentials and archived results are not deleted as part of
code removal. Old agent connections and refresh queues are not resumed.

## 7. Troubleshooting

| Symptom | Inspect | Action |
|---|---|---|
| Missing useful historical fix | Stored error, latest same-step bot update, human resolution and ranking trace | Refresh affected source context; preserve original values and timestamps |
| Outcome shown as a procedure | Actual Solution Applied text | Reject status-only text as corrective evidence |
| MCP unavailable/unauthorized | Token owner's email, MCP token scope, site access, organization policy | Repair the MCP search connection; preserve useful local evidence |
| No related open tickets | Extracted identifiers, conflicts, permissions, query bounds | Check exact references in Jira; do not infer a population total |
| Related lookup timeout | `related_ticket_timeout_seconds`, Jira latency | Report unavailable context while retaining historical guidance |
| Queued job after restart | Dispatcher lease, active jobs and publication state | Resume the current queue; do not create a second publisher |
| Old client requests agent preview | Client URL | Upgrade the client; retired endpoints return 404 |

### Proxy versus TLS

Use the operating-system trust store and configured CA bundle. Never disable TLS
verification as a repair. Check Jira and MCP connectivity independently.

### Production HTTPS

Set `APP_PUBLIC_BASE_URL` to the public HTTPS origin and configure
`SESSION_COOKIE_SECURE=true`. The legacy origin variable remains only as a cookie
security alias. There is no OAuth callback or redirect to register for this app.

### Cache diagnosis

Inspect semantic reranker cache status and source versions before attributing a
match to fresh model work. Live related-ticket checks use Jira REST; they do not
reuse a historical resolution as evidence that an order is currently open.

## 8. Memory, OOM and latency procedure

Lower latency and a successful single preview do not establish a safe concurrent
workload. Measure the actual target server. Record process RSS/peak RSS before and
after idle, one cold request, a warm repeat, ingestion and a representative
concurrent workload. Include PostgreSQL, Redis, the API and the scheduler in the
total host budget; do not count only Python.

On a Linux server, useful read-only starting commands are:

```sh
free -h
ps -eo pid,ppid,rss,%mem,args --sort=-rss
journalctl -k --since '1 hour ago'
```

For containers or systemd, inspect the actual memory limits, restart policy and
OOM events through that service manager. Set the memory budget from measured
peaks and host capacity; do not invent a universal safe RAM value. A hard cap
contains host impact but can still terminate the app. Investigate the first
OOM event and whether work resumed after restart.

Current protections include a preview lease, five selected evidence sources,
bounded stream text, and queues capped at ten knowledge jobs and 50 refreshes.
Limits cover different paths, and executor limits are per process. They are not
a global concurrency or RSS cap. The API can retain embedding models/Chroma, and
the separate scheduler can load its own copies. Upload parsing, ingestion and
main-path MCP hydration can have different peaks from a local-only review.

Start with one API worker and one scheduler for this deployment pattern. Do not
increase Uvicorn workers as an unmeasured latency fix: models can be duplicated
and persisted background-queue dispatch is not a distributed broker. If the
measured workload requires more parallelism, first design coordinated workers,
bounded admission and memory monitoring. Cache growth also consumes database
storage; write-triggered retention is not a total storage-size cap.

## 9. Deployment, backup and recovery

No service-manager/container definition for the active app is supplied in the
current tracked checkout. Discover the actual remote working directory, service
identity, launcher, revision, dependencies and data locations before writing a
deployment command. Do not reuse a legacy deployment script by name alone.

1. Record the deployed revision, active local diff/artifact and current process
   configuration. Confirm the target database and which process owns scheduling.
2. Arrange an application-consistent backup. Preserve the application database,
   `data/vectors/`, bootstrap configuration, and the matching `SESSION_SECRET` in
   protected storage. Uploaded originals are stored in the database. For SQLite,
   use a consistent SQLite backup or stop all writers before copying its files;
   copying only a live main file can omit WAL state.
3. Stop/drain the appropriate scheduler and API for the maintenance window.
   Pending knowledge jobs/refreshes can resume when the API starts. Do not erase
   database state or leases as routine upgrade preparation.
4. Deploy the intended application files, including required untracked new modules,
   and install `langchain-falloutassist/requirements.txt` into its service environment.
   Preserve operational `.env` values and data. Configuration examples are not
   production secrets or a replacement for existing configuration.
5. Start one API process, inspect startup and verify the page, settings, database,
   source counts and one authorized read-only preview.
   Application startup initializes the schema and resumes persisted knowledge work.
6. Verify the publishing mode before restarting the scheduler; enabled schedules
   may run immediately. Check timing/cache metadata, audit and service memory.

For rollback, restore compatible code/dependencies and the corresponding
configuration/data snapshot where schema compatibility requires it. Avoid
restoring old publication state and then immediately scanning: it may no longer
match Jira comments written since the backup. Reconcile publication IDs/audit and
keep publishing off during recovery verification.

`migrate_legacy.py` imports selected old-app state; imported rules are drafts.
`migrate_sqlite_to_postgres.py` requires an empty destination and an explicit
table allowlist. Its current list omits versioned-workaround and semantic-cache
tables. Review and reconcile the schema before using it for a populated instance;
do not call it a complete backup/restore or run it during a routine restart.
Changing the embedding model requires a planned full vector rebuild. A Jira
rebuild preserves uploads and restores their vectors, but is not a login, proxy
or live-context repair procedure.

### Retrieval upgrade: token passages and Rovo fallback

Back up configuration, source records, feedback, audit and vector data. Keep the
embedding model unchanged during this release. Agent removal does not require a
vector rebuild. Refresh affected historical tickets to adopt the stale-error parser
fix. New live lookups read current Jira fields directly.

On startup, interrupted review jobs resume and legacy agent branch state is
retired. Existing table columns and encrypted old records remain for compatibility.
After an approved deployment, verify the old agent endpoints return 404, normal
MCP search still works, lookup errors are distinguishable from no visible matches,
and a preview never posts comments. Do not run a publishing scan as a smoke test.

## 10. Coding-assistant handoff

### Required first reads

Read this SOP, README, `docs/retrieval-routing.md`, `docs/api-reference.md`, and
the actual graph in `falloutassist_next/workflow.py`. Check current git changes
before editing. Keep legacy 8010 code and services outside 8012 changes.

### Working boundaries

- Preserve field/comment provenance, human adoption, applicability and procedure versions.
- Keep live unresolved tickets separate from corrective resolution evidence.
- Do not restore independent agent OAuth/synthesis paths or background refresh loops.
- Retain MCP token search, Jira permissions, CSRF and FalloutAssist API key checks.
- Do not expose secrets or include real customer identifiers in committed fixtures.
- Deploy only with explicit confirmation, preserving the existing publication audit.

### Validation and review

Run affected tests for routing, related tickets, asynchronous reviews, knowledge
packages, API documentation, source quality, MCP errors and browser rendering.
Use temporary databases and mocked external operations. For live diagnosis, read
saved route/source origins and Jira evidence before changing ranking or confidence.
