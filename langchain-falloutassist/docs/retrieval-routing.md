# Current FalloutAssist retrieval and live context

The implementation is `falloutassist_next/workflow.py`. FalloutAssist produces one
proposal from local history, SOP evidence and optional Rovo MCP history search.
The independent Rovo agent/A2A integration is removed.

## Actual LangGraph

```mermaid
flowchart TD
  Start --> Route --> Load[Read current Jira ticket]
  Load --> Local[Local semantic and lexical retrieval + SOP search]
  Load --> Live[Read-only exact-reference open-ticket lookup]
  Local --> Choice{Configured retrieval mode}
  Choice -->|default combined mode| MCP[Rovo MCP keys + Jira resolution evidence]
  Choice -->|local-first or local-only| LR[Local reranker and assessment]
  LR -->|insufficient and MCP enabled| MCP
  LR -->|sufficient or MCP disabled| Ready[Retrieval ready]
  MCP --> Merge[Deduplicate and merge]
  Merge --> CR[Combined reranker and assessment]
  CR --> Ready
  Ready --> Join[Choose writer]
  Live --> Join
  Join --> Draft[Draft eligible guidance or faithful review lead]
  Draft --> Supervisor --> Gate[Evidence and safety gate]
  Gate --> Comment[Compose one suggestion with live context]
  Comment --> Persist[Save evidence and audit]
  Persist --> Publish[Optional Jira publication]
```

Configured Salesforce specialists also start after ticket load and join before the
writer. `live_related_tickets` writes its own state field so parallel branches do
not overwrite retrieval decisions. There are no external agent synthesis, citation
hydration or agent-reranker nodes.

## Routing decisions and evidence

`_after_local_search` selects default combined retrieval or local assessment.
`_after_local` calls MCP only when enabled and the selected local-first policy
needs more evidence. After combined assessment the graph proceeds to drafting or
review; it cannot loop into another external investigation.

Strong evidence requires the configured number of applicable, traceable sources,
real reranker relevance, sufficient source quality, and compatible procedures.
Similarity alone cannot authorize a workaround. `routing_min_sources` defaults to
1 and `routing_min_llm_relevance` to 0.75; these are configurable decision rules,
not measured probabilities of successful execution.

Different procedures are compared for prerequisites. Explicit contradictions,
missing context, unsupported quotations or unsafe revisions require review. Every
proposed action must preserve source conditions, order, negation and technical
values. An approved matching saved rule can supply its own controlled procedure.

The existing domain score is 65% error and 35% failed step when both are present.
RRF, lexical rank, order context, feedback, resolution detail and recency provide
other bounded signals. PostgreSQL text ranking and SQLite FTS/BM25 are different
lexical implementations. Candidate scores and confidence labels are not fix success
probabilities. Older than 90 days is a warning, not an automatic exclusion.

## Source extraction and provenance

Structured Jira business fields remain separate from description-derived context.
A later Salesforce bot observation can replace a stale selected error only when
the reporting bot account and orchestration item match, its timestamp follows
creation and explicit error/step changes, and it precedes resolution. Original
field values, selected comment IDs and observation times remain available.

SAC-900001 illustrates the bug: the field retained error 2001 but the later same-step
update recorded 36502 before resolution. A regression verifies that the latter
matches SAC-900002 while preserving the original value. Source context must be
refreshed for already stored records to adopt this parser correction.

Automation markers, administrative updates and closure noise cannot act as human
resolution evidence. Human adoption of a concrete earlier suggestion is usable
recorded evidence, with lineage preserved. Outcome-only notes such as “Order
Already Activated” or “Order was already cancelled in Salesforce” do not document
a corrective procedure. Jira closure alone does not verify external-system success.

## Live open tickets by exact references

`related_tickets.py` reads MSISDN (`customfield_10860`), BAN-CAN
(`customfield_13566`), Salesforce order (`customfield_18164`) and explicit order
numbers. Labelled description/summary fallbacks are permitted. Invalid or
conflicting values are not guessed or used as broad customer searches. These
identifiers are excluded from canonical semantic failure text.

The lookup uses the existing Jira REST search adapter with open SAC scope,
structured/text filters and `ORDER BY updated DESC`. Text fields use Jira phrase
search; every returned ticket is then checked for exact reference equality.
The current issue, other projects and terminal statuses are rejected. One bounded
text-only retry handles unsearchable custom fields. Source URLs, statuses and the
matched reference types are returned. Jira visibility and candidate caps limit
coverage; an empty visible result is not proof of a global absence.

JQL phrase syntax follows [Atlassian's operator documentation](https://support.atlassian.com/jira-software-cloud/docs/jql-operators/).
A read-only query on 30 October 2026 found
[SAC-900003](https://example.atlassian.net/browse/SAC-900003), then Escalated, sharing
the MSISDN with [SAC-900002](https://example.atlassian.net/browse/SAC-900002). Customer
reference values are omitted here. This checked site query behavior and visible
records; the new application path still requires an approved deployment.

This node runs beside historical retrieval. Its results go to the drafting context,
Jira comment, saved review and downstream `context_summary`. They never enter the
historical resolution pool, increase source counts or authorize a corrective action.
Sharing an account/order does not prove a blocking dependency or common root cause.
Lookup failures are shown as unavailable context without erasing good historical
evidence. Conflicting current identifiers require human verification.

## Runtime bounds

| Setting | Default | Purpose |
|---|---|---|
| `rovo_mcp_always_search` | true | Default local + MCP retrieval when MCP is enabled |
| `retrieval_top_k` | 20 | Candidate target per source; MCP discovery is capped |
| `rerank_pool_k` | 20 | Deduplicated comparison pool |
| `jira_review_top_k` | 5 | Final historical drafting sources |
| `local_retrieval_timeout_seconds` | 10 | Local search deadline |
| `rovo_retrieval_budget_seconds` | 8 | MCP discovery/hydration budget |
| `routing_rerank_timeout_seconds` | 10 | Relevance assessment deadline |
| `investigation_timeout_seconds` | 90 | Overall investigation budget |
| `related_ticket_lookup_enabled` | true | Enable read-only live context |
| `related_ticket_timeout_seconds` | 8 | Live lookup deadline |
| `related_ticket_limit` | 5 | Maximum related open tickets shown |

Technical failure (`error`, `timeout`, `unavailable`) is distinct from successful
search with empty/weak evidence. Useful local results survive remote failure.
Read-only timed-out work may finish in the bounded executor; publication stays on
the gated graph path. Time bounds and queue sizes are not guarantees about total
latency or process memory.

## Async UI, API and publication

Dashboard searches and scans queue one review through `progressive_reviews.py`.
The browser polls `review_status` and `result`; the worker resumes interrupted work
and avoids repeating an already completed publication. There is no second agent
worker, loading panel or delayed agent comment edit. The normal audited Jira
publisher still updates the existing 8012 suggestion when appropriate.

Publishing requires both the request flag and saved publishing settings. The
synchronous preview and downstream knowledge jobs never post. The latter return
schema `2.0` with one `proposals.falloutassist`, citations, review flags and live
context. Ready does not approve execution. Legacy job IDs remain readable, but
retired connections/refresh queues are not resumed.

Checks cover local/MCP routing, empty and failed retrieval, procedure conflicts,
source fidelity, stale-error selection, exact-reference lookup and its failure
states, queue recovery, publication controls, deleted endpoints, cookie security,
and dashboard rendering. Use isolated databases and mocked external calls.
