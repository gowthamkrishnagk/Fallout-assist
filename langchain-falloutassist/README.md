# FalloutAssist: LangGraph supervisor with Jira and Salesforce specialists

Implementation reviewed on **2026-10-30**. This document describes this checkout;
inspect the running process, saved settings and deployed revision before drawing
conclusions about another environment. See the [SOP](SOP.md) for commands,
troubleshooting, deployment and the coding-assistant handoff.

## Start here

The current local target is **http://127.0.0.1:8012**. Run from this directory:

```powershell
& .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8012 --workers 1 --access-log
```

Use this directory's virtual environment. Both this `app.py` and the repository's
root `app.py` import `falloutassist_next.web:app`; root `legacy_app.py` retains the
earlier implementation. The port is a launch option, not an application version.
The configured `public_base_url` is independent and still defaults to
`http://localhost:8010` in code; set it to the intended reachable URL before using
feedback links or live publishing.

| Read next | What it explains |
| --- | --- |
| [System overview](#system-overview) | Three separate request flows and storage responsibilities |
| [Flow](#flow) | Main FalloutAssist investigation and publish gate |
| [Downstream API](#downstream-knowledge-routing-api) | Asynchronous knowledge packages for another agent |
| [Storage](#what-is-stored) | Relational state, Chroma and evidence quality |
| [Setup](#setup) | Authentication and connection configuration |
| [Retrieval](#rovo-retrieval-and-composite-reranking) | Local/Rovo fusion and evidence-based reranking |
| [OKF SOPs](docs/okf-sops.md) | Structured Markdown import/export, applicability and lifecycle checks using the existing LangChain stack |
| [Automatic SOP conversion](docs/okf-sops.md#managed-knowledge-folder) | Dashboard uploads create procedures, retain originals, update index/log and index eligible content |
| [OKF quickstart](docs/okf-quickstart.md) | 100-line structure summary and a 100-line runnable Python starter |
| [Caches](#semantic-cache-for-ai-match-scores) | What Redis caches and what it does not cache |
| [Source map](#source-map-for-a-coding-assistant) | Files to inspect for a particular change |
| [Limits](#implemented-limits-and-open-constraints) | Memory, latency and deployment boundaries |

## System overview

```mermaid
flowchart TD
  J[Jira REST: current ticket] --> H[Local history and SOP retrieval]
  J --> O[Jira REST: related open tickets by exact references]
  H --> M[Optional Rovo MCP search and Jira evidence hydration]
  M --> R[Deduplicate, rank and assess evidence]
  R --> D[Draft a source-backed suggestion or a review lead]
  O --> D
  D --> G[Evidence and safety gate]
  G --> A[Save one FalloutAssist result and audit]
  A --> P[Optional Jira comment]
```

Rovo MCP discovers historical Jira candidates. FalloutAssist's own model drafts
the suggestion from fetched evidence. There is no separate Rovo agent, OAuth
connection, second synthesis, agent-loading comment or delayed agent comment edit.
Optional Salesforce specialists continue to provide read-only context.

Related open tickets are live context. They never qualify as human resolution
evidence or enter the historical workaround candidate pool.

## Flow

1. Ingest resolved/closed Jira history and eligible SOPs. Preserve field/comment
   provenance, human adoption, resolution versions and operational warnings.
2. Read the current ticket through Jira REST. Structured fields supply business
   context; a later timestamped Salesforce bot observation may correct a stale
   error only for the same orchestration step and reporting bot account.
3. Retrieve local semantic and lexical matches. With MCP enabled, the default is
   local top K plus MCP top K, one deduplication/merge and one relevance assessment.
   Disabling `rovo_mcp_always_search` restores local-first MCP fallback.
4. In parallel, query Jira for accessible open SAC tickets sharing exact MSISDN,
   BAN-CAN, Salesforce Order ID or explicit order-number references. Recheck each
   returned record; exclude the current ticket and terminal statuses. Missing or
   conflicting identifiers are not guessed.
5. Draft one FalloutAssist proposal from eligible historical evidence. Insufficient
   or contradictory evidence goes to human review. A status such as “already
   cancelled” alone cannot authorize a corrective procedure.
6. Apply the evidence gate, save the result and audit, then post/update the normal
   8012 Jira suggestion only when publishing is enabled and dry-run is off.

Dashboard ticket reviews and scans use a durable background queue. The browser
polls for one result. `/api/preview` and downstream knowledge jobs remain read-only.
See [retrieval routing](docs/retrieval-routing.md).

## Downstream knowledge routing API

Generate a named **FalloutAssist API key** in Configurations. Send
`Authorization: Bearer <key>` to submit a read-only job:

```http
POST /api/knowledge/jobs
Content-Type: application/json

{"issue_key":"SAC-12345"}
```

Poll the returned `status_url`. The package has schema version `2.0`, one
`proposals.falloutassist` object, source IDs/URLs, retrieval-route decisions,
confidence, `review_required`, and `context_summary.related_open_tickets`.
`ready` means processing finished; it does not approve execution.
`execution_guidance.may_execute` remains false. The consumer supplies its own
authorized action tools and applicability checks.

The persistent knowledge queue admits ten active jobs. Historical-source keys for
an independent synthesis are no longer accepted. Existing job IDs remain readable
through an upgrade adapter, which returns only the FalloutAssist proposal.
See [Swagger](/docs) and the [API reference](docs/api-reference.md).

## What is stored

- PostgreSQL (primary) or SQLite (explicit local fallback): settings, encrypted
  connection secrets,
  ingested resolution text, source quality tiers, versioned workarounds and release labels,
  approved rules, investigations, publication IDs, feedback, scan state, and a
  hash-linked application audit log.
- Chroma via LangChain: an independent persistent vector index of the ingested
  resolutions. PostgreSQL full-text search or SQLite FTS5 supplies lexical recall.
- Langfuse, if enabled: model and tool traces. The selected application database
  remains the application action audit; Langfuse is optional.

Source quality `high` / `medium` / `low` means how complete an ingested
resolution is. An investigation's tier is a separate decision about whether a
new Jira ticket has enough grounded evidence for a suggested workaround. A
similarity score is not a probability that a fix is correct.

Source quality is assessed automatically from the actual `Solution applied`,
`Resolution`, `Workaround`, or `Fix` field (including multiline values), with plain
resolution text as a fallback. Numbering does not establish quality, and high
source quality does not mean a human approved it. Explicit approval belongs to
admin-reviewed rules. Placeholder solutions, closure notices, Salesforce activity
snapshots and FalloutAssist comments cannot supply corrective evidence.

Local ingestion and Rovo hydration use one comment-selection policy, including
the same post-resolution age limit. Incremental ingestion reassesses unchanged
issues when the source-policy version changes; a destructive full rebuild is not
required to apply this policy. Existing saved investigations remain historical.

Before the drafting shortlist is cut, eligible sources are prioritized within the
retrieved/reranked pool. The final gate checks every action and every supporting
source against the failed operation, error message/code, known order context and
release. Shared error codes alone are insufficient. Exact resolution excerpts,
faithful action clauses, negation, technical values, conditions and prerequisite
order must be preserved. Ambiguous paraphrases and missing applicability context
produce a manual-review lead. Comments and feedback identify the actual primary
action source rather than an unrelated first retrieval result.

## Model display and document/SOP uploads

The Jira scope panel shows the current number of stored Jira tickets, the number
eligible for search, and the number retained only for review. Uploaded passages
are excluded from these ticket counts. Last-ingestion time and checked, changed
and unchanged counts describe the last completed run; running status refreshes
automatically.

Expand **Preview or edit saved JQL filters** to see the exact history and new-ticket
queries. Preview performs a read-only Jira search and shows sample ticket links
and a total when Jira provides one. Edit opens the corresponding Jira setup field;
unsaved drafts survive tab changes. Previewing a draft does not save it or ingest
tickets. **Save ticket filters** applies edits to subsequent syncs and reviews.

The dashboard displays the configured Azure chat deployment and embedding model
above every tab. Azure deployment names can be custom aliases; this display does
not infer a different underlying model name. Changes saved in Connections refresh
the model display immediately.

Use **Documents & SOPs** to upload PDF, DOCX, UTF-8 TXT or Markdown files up to
10 MB. PDFs must contain selectable text (OCR is not performed). Extracted text is
limited to 200,000 characters and PDFs to 100 pages. Add an optional title, document
type, failed step, error, order type/reason and release. Recognized structured
fields in the document fill missing applicability fields.

Original files and extracted text are retained in the application database.
Usable passages enter local semantic/lexical retrieval alongside Jira evidence;
uploads do not bypass the existing applicability gate. Long documents are split
into cited passages and require review of the complete procedure. The tab shows
searchable passage counts, extracted text, original downloads and removal controls.
An indexing failure retains the file and offers **Retry indexing**, without
leaving partially searchable evidence. Jira syncs preserve uploads, and full Jira
rebuilds restore their vectors. Upload/index/delete operations share the ingestion
lease to avoid racing a rebuild. API reads are available to anyone who can reach
the dashboard; mutations also require a CSRF token.

Endpoints: `GET/POST /api/documents`, `GET/DELETE /api/documents/{id}`,
`GET /api/documents/{id}/file`, and `POST /api/documents/{id}/index`.
Uploads use multipart form data with `file`, `title`, `kind` (`document` or `sop`),
`step`, `error`, `order_type`, `order_reason` and `release`. Install the updated
requirements before starting the app.

## Readable workaround procedures

Expanding a version in **Find a workaround** shows its stored resolution text
immediately. The `GET /api/workaround-versions/{version_id}` endpoint
loads full original comments and a current saved rewrite without invoking the LLM.
When no valid saved rewrite exists, the UI separately calls the
CSRF-protected `POST /api/workaround-versions/{version_id}/synthesis` endpoint.
The original remains readable while AI works, with an elapsed-time indicator.
Concurrent views share pending browser requests; reopening a saved procedure does
not start model work. It uses the saved
Azure chat connection and response temperature to rewrite the exact version as a
summary, numbered actions, applicability notes and missing details. Full stored
Jira resolution comments supplement the extracted solution only when that
solution matches the same version; newer, different fixes cannot leak into old
versions. Original comments and per-step supporting quotes remain visible.

A LangChain structured-output call writes the procedure, exact source quotes are
checked in code, and a second model call reviews its factual support. Salesforce
snapshots, assistant comments and automatic closures cannot become synthesized
procedures. Unavailable or ungrounded rewrites show a retry state with the source
still accessible. This feature does not execute fixes, change confidence or post
Jira comments. Generation and failures are audited, with optional Langfuse traces.

Successful rewrites are cached in application storage (PostgreSQL, or the explicit
SQLite fallback). Changes to evidence, version, release context, model deployment,
temperature or synthesis prompt invalidate the cache. Generation occurs only for
expanded versions; a shared lease prevents duplicate concurrent model calls.
No re-ingestion is needed when a matching full comment is already stored.
An accidental multiple-response model output gets at most one repair attempt per
model call, while evidence checks and semantic review still apply.

Run the isolated synthesis checks from this directory with
`python -m unittest discover -s tests -v`. Model calls are mocked and temporary
databases are used; application data and Jira publishing are not touched.

## Setup

Use Python 3.11 or later, PostgreSQL for shared storage, a configured chat model,
and the configured local or Azure embedding model. Redis with vector-search support
is optional when semantic caching uses the database backend.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `DATABASE_BACKEND`, `DATABASE_URL` and a strong `SESSION_SECRET` in `.env`.
Use `DATABASE_BACKEND=sqlite` for an isolated local installation. Set
`APP_PUBLIC_BASE_URL` for the public HTTPS origin and `SESSION_COOKIE_SECURE=true`
for HTTPS-only cookies. The former public-origin variable is read only as a cookie
security compatibility alias during upgrades.

Start the web app and scheduler in separate terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn falloutassist_next.web:app --host 127.0.0.1 --port 8012
.\.venv\Scripts\python.exe worker.py
```
### Accounts and sign-in

The dashboard requires sign-in. On the first visit with no accounts, the page asks
for the first admin; alternatively set `FALLOUTASSIST_ADMIN_USERNAME` and
`FALLOUTASSIST_ADMIN_PASSWORD` before the first start. Passwords only need 4 to 128
characters (no complexity rules, by request); they are stored as salted PBKDF2
hashes, and 10 wrong passwords lock an account for 15 minutes. Roles:
**viewer** reads monitoring, tracing, evals, the activity log and uses the read-only
chat; **admin** can also run previews, scans and ingestion, clear and re-ingest,
and change settings, connections, API keys and users (**Users & access**). Every
browser write still needs the session CSRF token; service calls keep using API keys.

### Clear and re-ingest Jira history

**Knowledge & ingestion > Clear and re-ingest** (or `POST /api/ingest/reset` with
`{"confirm": "CLEAR"}`) first checks that the saved history JQL returns tickets, then
removes all ingested Jira tickets and their vectors and runs a full ingest. Uploaded
documents, feedback, workaround versions and outcomes are kept.

In Configurations, save Jira URL/email/API token, AI connections, embedding model,
and feedback signing secret. In ingestion settings, save the historical and inflow
JQL and preview their scope before running. Do not reuse an embedding collection
with a different embedding model; plan a rebuild when changing models.

For optional Rovo MCP search, choose **Local history with Rovo MCP** and save the
Atlassian site/cloud ID, token owner's email and Atlassian MCP V2 token with the
required read/search permissions. This is a search connection; the application has
no agent OAuth flow. Organization token policies and Jira permissions still apply.

Publishing defaults off. Configure a reachable `public_base_url` and
`FEEDBACK_SECRET`, then explicitly enable publishing and disable dry-run when ready.
The open dashboard retains browser CSRF protection; service calls use named API keys.
See [SOP](SOP.md) for backup, deployment, recovery and verification.

## Rovo retrieval and composite reranking

Local search combines semantic retrieval with lexical search and bounded domain
ranking. The PostgreSQL backend uses full-text search; SQLite uses FTS/BM25. RRF
combines retrieval ranks. The 8010-compatible failure score uses 65% error and 35%
failed step when both are present, with configured bounded order-context, keyword
and feedback adjustments. Real AI relevance and source quality are separate checks.

MCP retrieves Jira keys; Jira REST hydrates and validates their resolution comments.
The graph retains useful local results through remote errors/timeouts. With default
combined retrieval, results are deduplicated, reranked and assessed once. In
local-first mode, sufficient local evidence skips MCP. There are no agent fallback
nodes. Weak, missing, unsupported or conflicting evidence produces review guidance.

Live related-ticket lookup runs beside history retrieval. Its settings are
`related_ticket_lookup_enabled`, `related_ticket_timeout_seconds` and
`related_ticket_limit`. It uses bounded Jira searches followed by exact identifier
checks. Results reflect current visibility and query limits, not a full population
count. Shared references do not establish a common cause or dependency.

## Semantic cache for AI match scores

The reranker uses **Redis + RedisVL `SemanticCache`** by default for shared AI
relevance scores. An optional **Application database** backend uses PostgreSQL or
the explicit SQLite fallback for small/local deployments. An exact repeat reuses
scores without computing another query embedding. RedisVL initializes its vector
dimensions once per worker/model using the existing embedding model. A similar query
can reuse them only when cosine similarity meets the configured threshold and
failed step, exact error text, order type, order reason and release match. Step,
error, order type and order reason must be present for semantic reuse; incomplete
queries allow exact reuse only. Numeric tokens, identifiers, negation and key
operation words must also match. These conservative guards intentionally reduce
cache hits when context is uncertain.

The cache requires identical candidate keys, complete resolution evidence,
procedure versions, source quality, prompt version, chat/embedding model settings
and connection revision. Evidence changes invalidate reuse even outside the text
excerpt sent to the model. Retrieval, feedback/outcome weights, drafting,
Salesforce checks and evidence/publishing gates still run for every investigation.
This caches ranking scores, not suggested comments or live system state. The
existing version-specific procedure synthesis cache remains separate.

In **Settings**, control **Reuse AI match scores**, the cosine similarity threshold
(default 0.97, allowed 0.90–1.00), lifetime (default 60 minutes) and maximum saved
reviews (default 1000). Caching is enabled by default. **Clear saved AI match scores**
invalidates scores across all workers and removes the configured namespace's Redis
entries; the CSRF-protected endpoint is
`POST /api/semantic-cache/clear`. Review details and `rerank_cache_lookup` audit
events distinguish exact hits, semantic hits, misses and cache failures. A hit
keeps its original model trace ID in cache metadata; it does not claim a new trace.

To configure Redis:

1. Install the updated `requirements.txt` in the application environment.
2. Provide a Redis 8+ instance with vector search (or a compatible Redis Cloud /
   Azure Managed Redis instance with RediSearch enabled). A plain Redis deployment
   without vector search cannot serve this cache.
3. In **Settings → Connections → Semantic cache**, save the Redis connection URL,
   such as `rediss://default:YOUR_PASSWORD@YOUR_HOST:6379/0`, and an application
   namespace. Use a unique namespace for each independent application/environment;
   workers sharing one application should use the same namespace and application
   database. The URL is encrypted and masked because it may contain credentials.
   `SEMANTIC_CACHE_REDIS_URL` and `SEMANTIC_CACHE_NAMESPACE` are environment
   fallbacks; neither needs to be checked into source control.
4. Select **Redis (shared cache)** as the match score cache backend. RedisVL creates
   and validates its own vector index on first use; allow the corresponding search,
   hash, expiry, sorted-set, script and unlink operations for this namespace.
   Existing indexes are never overwritten automatically. Model changes use a
   separate index to prevent incompatible vector dimensions from mixing.

The cache uses the existing Hugging Face embedding instance. Only query/scope hashes, embeddings,
validated scores, rationale and trace IDs are stored; query text is not stored in
the cache. Redis applies an absolute per-entry TTL; lookups do not extend it.
Numeric timestamp filters make reduced lifetimes apply immediately. A namespace
sorted set and atomic eviction script limit tracked entries across workers and
embedding models. The database backend prunes expired/oldest records on writes.
Cache or embedding failures fall back to normal AI scoring; Redis failures do not
silently switch to database caching. With Redis unconfigured, scoring still works
and the review records the cache as unavailable. Clearing during an outage still
invalidates old scores through a database generation token and returns a warning;
unremoved Redis keys expire by TTL. Concurrent misses may each calculate fresh
scores; cache upserts are deterministic within each query/scope/mode.

`python -m unittest discover -s tests -v` exercises real RedisVL query/schema/store
code with mocked Redis transport and models, alongside temporary-database tests.
Validate connectivity, Redis permissions and hit quality against the configured
server before relying on production caching; the isolated tests do not require or
modify a live Redis service.

## Jira publishing

The current local 8012 instance was last verified in preview mode. This is a saved
setting, not a permanent restriction or a statement about a remote server. Legacy
8010 deployments may exist separately; verify their process and settings before
operating them. Use the 8012 dashboard controls to enable or disable publishing. A ticket scan posts only
when publishing is enabled and preview-only is off; both settings start in preview mode.
Scans can post high, medium and low confidence results, each with human-review
warnings. If evidence does not support a fix, the comment provides a review notice
and available context instead. A change to the pipeline version causes matching
inflow tickets to be reassessed on a subsequent scan.
The synchronous `/api/preview` route never posts comments. LangChain comments use the `FA-LANGCHAIN-8012` marker and are kept separate from legacy
`FA-SUGGESTION` comments. If 8012 publishing is enabled later, configure a
reachable `public_base_url` and feedback secret first. The local audit records a
publish intent before the Jira API call and the resulting comment ID after
success. Use the dashboard's audit verification action to check the hash chain.

Dashboard searches and scans queue one FalloutAssist investigation. The worker
uses the configured local/MCP graph and publishes at most its normal suggestion
comment. Jobs resume after restart; one worker processes at most 100 active review
jobs, retaining finished queue records for seven days. Saved investigations keep
their existing retention. The API returns `review_status` and `result`.

The supervisor currently routes Jira suggestions and an optional Salesforce
read-only specialist. Register new specialists through
`falloutassist_next/specialist_registry.py`; each must implement the shared
manifest/invoke contract and return findings, source evidence, status, and
applicability in the shared specialist result shape. Configured specialists run
alongside Jira history retrieval; the supervisor combines their evidence before
comment composition. Jira comment publishing remains a separately controlled
final graph node.

## Source map for a coding assistant

All paths below are relative to this application directory.

| File | Responsibility |
| --- | --- |
| `app.py` | ASGI entry point; root `../app.py` also imports this application |
| `falloutassist_next/web.py` | FastAPI routes, open-access dashboard, CSRF/session and dashboard APIs |
| `static/dashboard.html` | Dashboard markup, styles and browser JavaScript; no separate frontend build |
| `falloutassist_next/config.py` | Bootstrap paths, defaults and configuration precedence |
| `falloutassist_next/storage.py` | PostgreSQL/SQLite persistence, encrypted secrets, audit, leases, versions and feedback |
| `worker.py`, `falloutassist_next/service.py` | Separate scheduler process, ingestion/scan leases and scan deduplication |
| `falloutassist_next/plugins.py` | Jira REST client, resolution-comment selection, ingestion, local/MCP fusion and publisher |
| `falloutassist_next/history.py` | Failure parsing, Hugging Face embeddings, Chroma and lexical recall |
| `falloutassist_next/related_tickets.py` | Exact-reference, read-only open SAC ticket lookup |
| `falloutassist_next/rovo.py` | MCP search adapter used by the main FalloutAssist retrieval path |
| `falloutassist_next/workflow.py` | Investigation LangGraph, supervisor, quality gate, comment composition and optional publishing |
| `falloutassist_next/agent.py`, `jira_specialist.py`, `quality.py` | Grounded Jira generation, applicability and action-evidence checks |
| `falloutassist_next/reranker.py`, `semantic_cache.py`, `redis_cache.py` | Composite relevance scoring, conservative cache reuse and RedisVL backend |
| `falloutassist_next/knowledge_router.py` | Single-proposal knowledge graph, persistent job queue and downstream package assembly |
| `falloutassist_next/documents.py`, `synthesis.py` | Uploaded SOP/document indexing and version-specific procedure rewrites |
| `falloutassist_next/specialist_registry.py`, `specialists.py`, `salesforce.py` | Specialist manifests and optional read-only Salesforce investigation |
| `tests/` | Existing isolated unit tests; select relevant files for a change |
| `migrate_legacy.py`, `migrate_sqlite_to_postgres.py` | Explicit migration utilities; inspect current table coverage before use |

### Embedding and configuration details

The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`, loaded
through `HuggingFaceEmbeddings`. Azure supplies chat/reranking, not the default
local embeddings. The actual deployment/model values can be overridden in the UI.

`HistoryIndex.upsert_many()` embeds a failure signature plus overlapping passages
from the selected resolution or document reference. `EmbeddingWindow` uses the
loaded model's tokenizer and `max_seq_length` to fit the entire vector input,
including its context prefix and special tokens (256 tokens for default MiniLM).
Every vector retains its original source key; multiple passages cannot vote more
than once for a source in RRF. The persistent Chroma collection is
`jira_history_v1` under `data/vectors/`. Full source/resolution text and quality
remain in the relational database for evidence checks. Token passages do not
replace the complete source or approve a partial SOP procedure.

Local keyword recall prioritizes the explicit error code and error text before
the failed-step words. It deduplicates and bounds queries to 32 terms, with higher
field weights for errors and steps. SQLite uses FTS5 BM25; PostgreSQL uses weighted
full-text `ts_rank`, not BM25. RRF combines the lexical and vector ranks before
the existing AI relevance and evidence checks.

### Updating vectors and measuring retrieval

Existing vectors need to be re-embedded for resolution passages and token-safe
inputs to take effect. After backing up the data and choosing a maintenance window,
run these commands from the application directory:

```powershell
& .\.venv\Scripts\python.exe reindex_history.py
& .\.venv\Scripts\python.exe reindex_history.py --apply
```

The first command only reports the usable source count. `--apply` takes the history
write lease and re-embeds stored usable sources without querying Jira or posting
comments. It preserves source identities, evidence, uploads, feedback and outcomes.
It changes `data/vectors/` and invalidates corpus-dependent score reuse. Normal
ingestion also refreshes unchanged tickets when the embedding-index version changes;
it performs that pass once and refreshes uploaded vectors too. A new model with a
different dimension still requires the existing full vector rebuild procedure.
More passages increase vector count and storage; measure memory after re-indexing.

For a real SAC benchmark, put independently verified cases in an ignored private
file such as `data/evaluation/sac-cases.jsonl`. Each line follows this structure;
the identifiers below are fictional and must be replaced with confirmed cases:

```json
{"id":"case-1","issue_key":"SAC-10001","query_text":"Summary: Add-on cancellation failed\nFailed Step: Cancel Addon\nError: 14047 | Invalid client plan instance identifier","expected_source_keys":["SAC-10000"],"verified":true}
```

Label only historical tickets whose procedures have been independently confirmed
to apply. Do not use the assistant's existing suggestions as assumed correct labels.
The current ticket is excluded automatically to prevent testing against itself.

```powershell
& .\.venv\Scripts\python.exe evaluate_retrieval.py --cases data/evaluation/sac-cases.jsonl --top-k 5
```

This runs local retrieval only and reports hit rate, recall and MRR at top-k, plus
p50/p95 elapsed time. It neither drafts nor posts. Model initialization is included
in elapsed time when cold. Reports omit query text but contain ticket keys: keep
both cases and reports private. Expected source keys must exist in usable local
history. Cases containing only `issue_key` require explicit
`--fetch-current-issues`, which reads current descriptions through Jira REST.
These metrics evaluate historical-ticket recall, not whether a generated fix works.
No production accuracy percentage is established without such verified labels.

Connection values saved in the UI override `.env` fallbacks, including explicitly
saved empty values. `load_dotenv(..., override=False)` means inherited process
environment values take precedence over `.env`. Database and session settings
are bootstrap environment configuration. Changing `.env` alone may therefore
have no effect until the right saved connection and process environment are checked.

### Cache responsibilities

| Cache/state | Purpose |
|---|---|
| Reranker semantic cache in Redis or database | Reuse compatible relevance assessments under version/context checks |
| Process-local embedding and Chroma clients | Reuse model/client objects; not a process memory cap |
| Persisted source documents and workaround versions | Historical evidence, provenance and feedback lineage |
| Encrypted knowledge job records | Durable downstream request status and one FalloutAssist package |

There is no agent-history or synthesis cache in the active retrieval path. Saved
legacy integration rows are inert and are not used to establish connections.

## Implemented limits and open constraints

- Review and knowledge queues are bounded and persistent. They do not impose an
  overall process RSS cap; measure model, vector-index and concurrent request memory.
- MCP discovery has a bounded candidate pool and can return fewer than requested.
- Live related-ticket search is limited by Jira visibility, a candidate bound and
  an execution deadline. An unavailable lookup is not reported as zero open tickets.
- Human-recorded actions and repeated adoption are evidence of recorded actions;
  Jira closure alone does not verify downstream system success.
- Current approved SOPs, applicability and version conflicts take precedence over
  simple occurrence counts. Workaround frequency is not a success probability.
- No live accuracy percentage is claimed without a reviewed evaluation set.
- Existing historical sources need a refresh to adopt the stale-error parser fix.
  Agent removal and live lookup do not require clearing the corpus.
- Deploy only after explicit user confirmation. Preserve historical audit records,
  source provenance, feedback, configuration secrets and existing 8012 comment IDs.
# GPT-6.1 Terra chat setup

For an Azure deployment, in **Settings and configurations → AI service** select
**Azure GPT-6.1 Terra (Responses API)** and enter the HTTPS Azure resource origin,
the resource API key, the exact Azure deployment name and a reasoning effort.
The app calls the Azure v1 Responses endpoint using the deployment name. These
settings are separate from the existing Azure chat/embedding credentials. The
Azure resource must actually provide Terra and the Responses API; configuring a
name alone cannot create or validate a deployment. The existing Azure chat mode
remains active until you save a different provider.

In **Settings and configurations → AI service**, select **OpenAI Responses API**,
choose **GPT-6.1 Terra**, select a reasoning effort and enter an OpenAI API key,
then save connections. The OpenAI project must have billing and model access.
This sends ticket context and retrieved evidence to OpenAI; use it only when your
organisation authorises that provider and data transfer. The key is stored as
an encrypted secret and is never returned by the settings API. Do not paste it
into documentation or source control.

Terra uses LangChain's Responses API for structured outputs and tool calls. The
default effort is `medium`; `none`, `low`, `high`, `xhigh` and `max` are also
available. Higher reasoning can increase latency and token use. Temperature is
sent only with `none`; other reasoning levels omit it. OpenAI response storage is
disabled (`store=false`). Existing Azure chat remains the default. Azure endpoint,
deployment and API version remain configured separately; this option does not
claim Terra is available in your Azure resource. Embeddings retain their current
provider and model, so changing the chat model does not require re-ingestion.

Update dependencies in the application virtual environment with
`python -m pip install -r requirements.txt` before running this version. Verify
quality, latency and costs with representative tickets before production use.
See [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra)
and [GPT-6 parameter guidance](https://developers.openai.com/api/docs/guides/latest-model).
# Salesforce read-only lookup setup

The Salesforce specialist builds bounded SOQL queries from an allowlist of
objects and fields; the agent cannot run arbitrary SOQL or change records.
Install dependencies with `python -m pip install -r requirements.txt`.
In **Settings and configurations → Salesforce lookup**, choose **Salesforce
CLI login** and enter the alias or username of an org already authorised to
the OS account running the app. The CLI (`sf`) must be installed and on that
account's PATH. Local CLI authentication does not automatically transfer to a
server or container. The app obtains the instance URL and refreshed access
token from CLI JSON in memory and uses Simple Salesforce for the query; it
does not print the token. Alternatively, the existing saved-token mode uses
the configured HTTPS instance URL and access token. Salesforce permissions and
field visibility of the authenticated user still apply. Review data-sharing
requirements before allowing model processing of retrieved records.

Automatic Salesforce lookup is paused pending an approval workflow. A configured
specialist reports `approval_required` and does not execute queries. The
programmatic tool-calling approval workflow is not yet implemented.
# Agent chat

The **Agent chat** tab accepts a Jira ticket key and uses a LangChain agent tool
to start the existing read-only review. The resulting job uses the configured
local/Rovo retrieval, evidence gate, and related open-ticket lookup. The chat
shows the gated suggestion and available related tickets. It does not publish
comments. Chat history is kept in the browser for the current page; follow-up
messages redisplay the last review rather than generating a free-form answer.
Ask "show inflow tickets" to list up to ten issues from the saved Jira inflow
JQL and select one for review. The saved JQL determines their order; use
`ORDER BY created DESC` in that filter if newest-created tickets should appear first.
If the chat model cannot route the request, the app starts the same read-only
review directly. Salesforce automatic queries are paused pending a separate
human-approval flow; NSL MCP is not implemented.

