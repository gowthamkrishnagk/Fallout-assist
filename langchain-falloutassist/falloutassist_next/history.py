"""Owned historical index using LangChain documents and Chroma retrieval."""

from __future__ import annotations

import re
import uuid
from time import monotonic, time
from functools import lru_cache

from chromadb.errors import InternalError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import AzureOpenAIEmbeddings

from . import storage
from .config import VECTOR_DIR, config_value
from .embedding_text import EmbeddingWindow, TiktokenOffsets
from .domain_ranking import candidate_order, rank_candidate
from .signatures import extract_error_code  # noqa: F401  (re-exported for callers)

EMBEDDING_INDEX_VERSION = "dual-token-passages-v3"


def field(text: str, *names: str) -> str:
    for name in names:
        label = rf"\*{{0,2}}[ \t]*{re.escape(name)}[ \t]*\*{{0,2}}[ \t]*:[ \t]*\*{{0,2}}"
        patterns = (
            rf"(?im)^[ \t]*{label}[ \t]*([^\r\n]+)$",
            rf"(?im)^[ \t]*\|{{1,2}}[ \t]*{re.escape(name)}[ \t]*\|{{1,2}}[ \t]*([^\r\n|]+)",
        )
        for pattern in patterns:
            found = re.search(pattern, text)
            if found:
                return found.group(1).strip(" |*\t")[:500]
    return ""


def parse_failure(text: str) -> tuple[str, str]:
    step = field(text, "Failed Step", "Step")
    error = field(text, "Error Description", "Error Code", "Error")
    # Fallout Jira summaries put the step inline after other text, for example:
    # "ORDER_FALLOUT: ... - Failed Step: Activate Account - Order: ...".
    # The structured field parser above intentionally handles standalone labels;
    # this fallback extracts the inline summary form used by the live project.
    if not step:
        match = re.search(
            r"(?i)\bFailed\s+Step\s*:\s*(.+?)(?:\s+-\s*Order\s*:|\n|$)", text)
        if match:
            step = match.group(1).strip(" -*|\t")[:500]
    return step, error


def _code(text: str) -> str:
    return extract_error_code(text)


@lru_cache(maxsize=4)
def _embedding_client(model_name: str, endpoint: str, api_key: str,
                      api_version: str):
    """Build the configured embedding client, keyed by its connection settings."""
    if model_name.startswith("azure:"):
        deployment = model_name.partition(":")[2].strip()
        if not deployment or not endpoint or not api_key:
            raise RuntimeError("Azure embedding deployment, endpoint, and API key must be configured")
        return AzureOpenAIEmbeddings(
            azure_deployment=deployment,
            azure_endpoint=endpoint,
            api_key=api_key,
            openai_api_version=api_version,
            chunk_size=32,
            # Bounded per request, so an abandoned search or ingest call cannot hang a thread.
            timeout=60,
            max_retries=8,
            retry_min_seconds=1,
            retry_max_seconds=60,
        )
    return HuggingFaceEmbeddings(model_name=model_name)


def _embeddings_for_model(model_name: str):
    return _embedding_client(
        model_name,
        config_value("AZURE_OPENAI_ENDPOINT"),
        config_value("AZURE_OPENAI_API_KEY"),
        config_value("AZURE_OPENAI_API_VERSION"),
    )


@lru_cache(maxsize=2)
def _store_for_model(model_name: str) -> Chroma:
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = _embeddings_for_model(model_name)
    return Chroma(collection_name="jira_history_v1", embedding_function=embeddings,
                  persist_directory=str(VECTOR_DIR),
                  collection_metadata={"hnsw:space": "cosine"})


def _store() -> Chroma:
    return _store_for_model(config_value("EMBEDDING_MODEL"))


def _reopen_store() -> None:
    """Forget the open index. Chroma keeps it in memory, so after another process (the history
    refresh) has written to it, every search here fails with "Error finding id" until reopened."""
    from chromadb.api.shared_system_client import SharedSystemClient
    _store_for_model.cache_clear()
    SharedSystemClient.clear_system_cache()


def _embedding_window() -> EmbeddingWindow:
    model_name = config_value("EMBEDDING_MODEL")
    if model_name.startswith("azure:"):
        deployment = model_name.partition(":")[2].strip()
        return EmbeddingWindow(TiktokenOffsets(deployment), 8191)
    client = _embeddings_for_model(model_name)._client
    return EmbeddingWindow(client.tokenizer, client.max_seq_length)


def _candidate(key: str, step: str, error: str, query_context: dict, settings: dict,
               score: float, retrieval_score: float, keyword_rank: int | None,
               strict_applicability: bool = True) -> dict | None:
    """One retrieval candidate in the shape every later stage expects, or None if unusable."""
    row = storage.source_document(key)
    if not row or storage.source_tier(row["source_type"], key) == "low":
        return None
    metadata = row.get("metadata") or {}
    # Earlier parsing could consume the next label when Order Reason
    # was blank. Treat that stored artifact as unknown until reingested.
    historical_reason = metadata.get("order_reason") or ""
    if re.match(r"(?i)^\s*order\s*type\s*[:|]", historical_reason):
        historical_reason = ""
    if row["source_type"] == "doc" and metadata.get("okf") is not None:
        from .quality import source_quality, applicability_matches
        if (source_quality("doc", {**metadata, "step": row["step"], "error": row["error"]}, row["body"])[0] == "low"
                or (strict_applicability and not applicability_matches(metadata, query_context))):
            return None
    current_workaround = storage.current_workaround_version(key)
    query_code, candidate_code = _code(error), _code(row["error"])
    if query_code and candidate_code and query_code != candidate_code:
        return None
    net = storage.feedback_net(key, step, error, (current_workaround or {}).get("id", ""))
    candidate = {
        "type": row["source_type"], "key": key, "summary": row["summary"],
        "url": (settings["public_base_url"].rstrip("/") + row["url"]
                if row["source_type"] == "doc" and row["url"].startswith("/") else row["url"]),
        "comment": row["body"], "step": row["step"],
        "filename": metadata.get("filename", ""),
        "kind": metadata.get("kind", ""),
        "chunk_count": metadata.get("chunk_count", 1),
        "description": metadata.get("description", ""),
        "keyword_rank": keyword_rank,
        "error": row["error"], "order_reason": historical_reason,
        "order_type": metadata.get("order_type", ""),
        "release": metadata.get("release", ""),
        **{name: metadata.get(name) for name in ("account_type", "billing_type", "target_system", "repeats_automated_suggestion", "human_adopted_suggestion", "verification_state")},
        "updated_at": row.get("issue_updated", ""),
        "resolution_at": metadata.get("resolution_at", ""),
        "resolution_comment_id": metadata.get("resolution_comment_id", ""),
        "error_source": (metadata.get("ticket_context") or {}).get("origins", {}).get("error", {}),
        "resolution_attribution": metadata.get("resolution_attribution", ""),
        # e.g. cancelled_ticket_diagnosis: the action was diagnosed but never confirmed by a resolution.
        "resolution_selection": metadata.get("resolution_selection", ""),
        "resolution_event_at": metadata.get("resolution_event_at", ""),
        "workaround_version": current_workaround,
        "score": score, "semantic_score": score,
        "retrieval_score": retrieval_score, "rrf_score": retrieval_score,
        "feedback_net": net,
    }
    if metadata.get("okf") is not None:
        candidate["okf"] = metadata["okf"]
    # Reassess with the current policy: a stored tier may predate it. Outcome-only and
    # generated notes stay visible as observed context but cannot take an evidence slot.
    from .quality import QUALITY_POLICY_VERSION, evidence_class, source_quality
    assessed = {**metadata, "step": row["step"], "error": row["error"]}
    evidence = evidence_class(row["source_type"], assessed, row["body"])
    tier, reasons = source_quality(row["source_type"], assessed, row["body"])
    candidate.update(evidence_class=evidence["evidence_class"], evidence_conditions=evidence["conditions"],
                     destructive_action=evidence["destructive"], assessed_tier=tier,
                     quality_policy_version=QUALITY_POLICY_VERSION)
    if tier == "low":
        candidate.update(observed_only=True, observed_reasons=reasons)
    return candidate


SOP_MIN_MATCH = 0.6


def _sop_match(step: str, error: str, source: dict, context: dict) -> float:
    """How well an SOP's declared failure fits this ticket, from 0 to 1.

    The error must match: the same code, and the same text, the same text with extra
    words appended (index-sheet notes such as "_Port Out"), or near-identical wording.
    A step that differs or only extends the other lowers the score; so does an order
    reason or customer segment the SOP does not list. A different order type, release,
    billing type or target system excludes the SOP.
    """
    from .quality import _failure_error_text, _failure_text, context_value_matches
    from .fallout_context import context_conflicts
    if _code(error) != _code(source.get("error", "")):
        return 0.0
    mine, theirs = _failure_error_text(error), _failure_error_text(source.get("error", ""))
    if mine == theirs:
        error_fit = 1.0
    elif min(len(mine), len(theirs)) >= 12 and (theirs.startswith(mine) or mine.startswith(theirs)):
        error_fit = 0.9
    else:
        left, right = set(mine.split()), set(theirs.split())
        error_fit = 0.75 * len(left & right) / len(left | right) if left | right else 0.0
    ours, its = _failure_text(step).split(), _failure_text(source.get("step", "")).split()
    if not its:
        step_fit = 0.8
    elif ours == its:
        step_fit = 1.0
    elif min(len(ours), len(its)) >= 3 and (ours[:len(its)] == its or its[:len(ours)] == ours):
        step_fit = 0.9
    else:
        step_fit = 0.7
    fit = error_fit * step_fit
    for name in ("order_type", "release"):
        if source.get(name) and context.get(name) and not context_value_matches(name, context[name], source[name]):
            return 0.0
    if source.get("order_reason") and not context_value_matches("order_reason", context.get("order_reason") or "",
                                                                  source["order_reason"]):
        fit *= 0.9
    conflicts = context_conflicts(source, context)
    if any(reason != "Incompatible account type" for reason in conflicts):
        return 0.0
    return fit * (0.9 if conflicts else 1.0)


def sop_candidates(query_text: str, exclude_keys: set[str], limit: int = 3) -> list[dict]:
    """The SOP passages that match this failure, found apart from the ticket search.

    With about 20,000 past tickets and a few hundred SOP passages, SOPs rarely win a
    shared top-k slot. Each SOP declares its failed step and error, so it is scored
    directly (see _sop_match). Matches join the ticket candidates and go through the
    same reranker and evidence gates.
    """
    step, error = parse_failure(query_text)
    if not error:
        return []
    query_context = {
        "order_type": field(query_text, "Order Type", "OrderType", "Order Type Failed"),
        "order_reason": field(query_text, "Order Reason", "OrderReason", "Reason"),
        "release": field(query_text, "Release", "Release Version", "Software Release"),
        "account_type": field(query_text, "Account type", "Customer Segment"),
        "billing_type": field(query_text, "Type of Payment", "Billing Type"),
        "target_system": field(query_text, "Target System"),
    }
    settings = storage.settings()
    scored = []
    with storage.connect() as db:
        keys = [row[0] for row in db.execute("SELECT source_key FROM source_docs WHERE source_type='doc'")]
    for key in keys:
        if key in exclude_keys:
            continue
        row = storage.source_document(key)
        if not row or not row.get("error"):
            continue
        score = _sop_match(step, error, {**(row.get("metadata") or {}), "step": row["step"], "error": row["error"]},
                           query_context)
        if score < SOP_MIN_MATCH:
            continue
        candidate = _candidate(key, step, error, query_context, settings, score, score, None,
                               strict_applicability=False)
        if candidate is None:
            continue
        candidate["retrieval_origins"] = ["local", "sop"]
        candidate = rank_candidate(candidate, step, error, query_context, settings, None)
        if candidate is not None:
            # rank_candidate rewrites score lexically; the SOP fit is kept for selection.
            candidate["sop_match"] = round(score, 3)
            scored.append(candidate)
    scored.sort(key=lambda candidate: candidate["sop_match"], reverse=True)
    return scored[:limit]


def _write_batch(store: Chroma, documents: list[Document], identifiers: list[str], guard) -> None:
    """Embed, then write. Written vectors stay invisible until their generation is activated."""
    embeddings = store.embeddings.embed_documents([document.page_content for document in documents])
    guard()
    store._collection.upsert(ids=identifiers, embeddings=embeddings,
                             metadatas=[document.metadata for document in documents],
                             documents=[document.page_content for document in documents])


# A generation not activated within this time belongs to a failed or abandoned
# attempt and may be removed. Younger inactive generations may still be in progress.
ORPHAN_GENERATION_SECONDS = 3600


def _new_generation() -> str:
    return f"{int(time())}-{uuid.uuid4().hex[:12]}"


def _generation_age(generation: str) -> float:
    try:
        return time() - int(generation.split("-", 1)[0])
    except (ValueError, AttributeError):
        return float("inf")


class HistoryIndex:
    """Chroma vectors replaced one source at a time through staged generations.

    Each source's vectors carry a ``generation``. A replacement writes a new
    generation next to the active one, checks that every vector arrived, then makes
    it active with one database update (fenced, see storage.fenced) and only then
    deletes the generation it replaced. Search accepts only active-generation
    vectors, so a failure at any point leaves the previous vectors searchable and
    never shows a mix of old and new passages.
    """

    def reset(self) -> None:
        """Drop the current vector collection before an explicit full rebuild."""
        store = _store()
        store.delete_collection()
        _store_for_model.cache_clear()
        storage.clear_vector_generations()

    def upsert(self, item: dict) -> None:
        self.upsert_many([item])

    def _documents(self, item: dict, generation: str, window) -> list[tuple[str, Document]]:
        key = item["source_key"]
        context = {**(item.get("metadata") or {}), **item, "error_code": extract_error_code(item.get("error", ""))}
        metadata = {"source_key": key, "embedding_version": EMBEDDING_INDEX_VERSION, "generation": generation}
        documents = [(f"{key}::{generation}", Document(page_content=window.failure_text(context),
                                                       metadata={**metadata, "vector_leg": "failure"}))]
        for leg in ("step", "error"):
            if not item.get(leg):
                continue
            leg_context = ({"step": item["step"], "order_type": context.get("order_type", ""),
                            "order_reason": context.get("order_reason", "")} if leg == "step" else
                           {"error": item["error"], "error_code": extract_error_code(item["error"])})
            documents.append((f"{key}::{generation}::{leg}", Document(page_content=window.failure_text(leg_context),
                                                                      metadata={**metadata, "vector_leg": leg})))
        body = item.get("workaround_text") or item.get("body") or ""
        prefix = window.failure_text(context, max(24, window.limit // 3))
        for number, passage in enumerate(window.passages(body, prefix), 1):
            documents.append((f"{key}::{generation}::passage:{number}",
                              Document(page_content=passage, metadata={**metadata, "vector_leg": "resolution"})))
        return documents

    def upsert_many(self, items: list[dict], guard=None, on_done=None) -> None:
        """Replace each source's vectors; ``on_done(key)`` runs after a source is complete.

        ``guard`` raises when the caller no longer owns the index lease. Memory stays
        bounded: at most one source's passages and one 64-vector batch at a time.
        """
        guard = guard or (lambda: None)
        store, window = (_store(), _embedding_window()) if items else (None, None)
        for item in items:
            key, generation = item["source_key"], _new_generation()
            documents = self._documents(item, generation, window)
            for start in range(0, len(documents), 64):
                batch = documents[start:start + 64]
                _write_batch(store, [document for _, document in batch], [identifier for identifier, _ in batch], guard)
            written = store.get(where={"$and": [{"source_key": key}, {"generation": generation}]}, include=[])["ids"]
            if len(written) != len(documents):
                raise RuntimeError(f"Vector replacement for {key} is incomplete; the previous vectors stay active")
            guard()
            replaced = storage.activate_vector_generation(key, generation)
            self._remove_inactive(store, key, keep=generation, replaced=replaced)
            if on_done:
                on_done(key)

    def _remove_inactive(self, store, key: str, keep: str, replaced: str) -> None:
        """Delete retired generations, legacy vectors and abandoned attempts only.

        Retired generations were once active and are recorded at activation, so a
        failed cleanup is retried next time. A younger never-activated generation may
        belong to a run still writing it, so it is left for later; it is never
        searchable in the meantime.
        """
        retired = storage.retired_generations(key) | {replaced, storage.LEGACY_GENERATION}
        existing = store.get(where={"source_key": key}, include=["metadatas"])
        obsolete = [identifier for identifier, metadata in zip(existing["ids"], existing["metadatas"])
                    if (generation := (metadata or {}).get("generation", storage.LEGACY_GENERATION)) != keep
                    and (generation in retired or _generation_age(generation) > ORPHAN_GENERATION_SECONDS)]
        if obsolete:
            store.delete(ids=obsolete)
        storage.forget_retired_generations(key, retired - {keep})

    def delete(self, key: str) -> None:
        self.delete_many([key])

    def delete_many(self, keys: list[str], guard=None, on_done=None) -> None:
        """Remove sources from vector search: deactivate first (fenced), then delete."""
        guard = guard or (lambda: None)
        store = _store() if keys else None
        for key in keys:
            guard()
            replaced = storage.activate_vector_generation(key, storage.NO_GENERATION)
            self._remove_inactive(store, key, keep=storage.NO_GENERATION, replaced=replaced)
            if on_done:
                on_done(key)

    def vectors_match(self, item: dict) -> bool:
        """True when the active vectors of this source hold exactly the text it would embed."""
        store, window = _store(), _embedding_window()
        key = item["source_key"]
        expected = sorted(document.page_content for _, document in self._documents(item, "check", window))
        existing = store.get(where={"source_key": key}, include=["documents", "metadatas"])
        active = storage.active_generations([key]).get(key, storage.LEGACY_GENERATION)
        current = sorted(text for text, metadata in zip(existing["documents"], existing["metadatas"])
                         if (metadata or {}).get("generation", storage.LEGACY_GENERATION) == active)
        return current == expected

    @staticmethod
    def active_hits(hits: list) -> list:
        """Keep only vectors of each source's active generation."""
        keys = [doc.metadata.get("source_key", "") for doc, _ in hits]
        active = storage.active_generations([key for key in keys if key])
        return [(doc, distance) for doc, distance in hits
                if doc.metadata.get("source_key")
                and doc.metadata.get("generation", storage.LEGACY_GENERATION)
                == active.get(doc.metadata["source_key"], storage.LEGACY_GENERATION)]

    def _vector_hits(self, query: str, step: str, error: str, top_k: int) -> list:
        store, hits = _store(), []
        if storage.get_state("embedding_index_version") == EMBEDDING_INDEX_VERSION:
            for leg, value in (("step", step), ("error", error)):
                if value:
                    leg_query = _embedding_window().failure_text({leg: value})
                    hits.extend(store.similarity_search_with_score(leg_query, k=250, filter={"vector_leg": leg}))
        # Keep the old index usable until the versioned refresh ends.
        return hits or store.similarity_search_with_score(query, k=min(500, max(250, top_k * 8)))

    def search(self, query_text: str, top_k: int, min_score: float,
               exclude_keys: set[str], *, keyword_only: bool = False) -> dict:
        started = monotonic()
        timings = {}
        step, error = parse_failure(query_text)
        if not storage.usable_document_count():
            return {"candidates": [], "strong": [], "context": [], "best_score": 0.0,
                    "query_step": step, "query_error": error, "threshold": min_score}
        summary_match = re.search(r"(?im)^\s*Summary\s*:\s*(.+)$", query_text)
        summary = summary_match.group(1).strip()[:300] if summary_match else ""
        order_reason = field(query_text, "Order Reason", "OrderReason", "Reason")
        vector_scores: dict[str, float] = {}
        dense_keys: list[str] = []
        settings = storage.settings()
        if not keyword_only:
            try:
                query = _embedding_window().failure_text({
                    "error_code": extract_error_code(error), "error": error, "step": step,
                    "order_reason": order_reason, "summary": summary})
                try:
                    hits = self._vector_hits(query, step, error, top_k)
                except InternalError:
                    _reopen_store()
                    hits = self._vector_hits(query, step, error, top_k)
                # Staged or replaced generations are never searchable.
                hits = self.active_hits(hits)
                for doc, distance in hits:
                    key = doc.metadata.get("source_key", "")
                    if key:
                        if key not in vector_scores:
                            dense_keys.append(key)
                        vector_scores[key] = max(vector_scores.get(key, 0.0),
                                                 max(0.0, min(1.0, 1.0 - float(distance))))
                legs = {}
                for doc, distance in hits:
                    leg, key = doc.metadata.get("vector_leg"), doc.metadata.get("source_key")
                    if leg in {"step", "error"} and key:
                        scores = legs.setdefault(leg, {})
                        scores[key] = max(scores.get(key, 0), max(0, min(1, 1 - float(distance))))
                if legs:
                    weights = {"step": 1 - settings["error_weight"], "error": settings["error_weight"]}
                    total = sum(weights[leg] for leg in legs)
                    if total:
                        vector_scores = {key: sum(weights[leg] * scores.get(key, 0) for leg, scores in legs.items()) / total
                                         for key in vector_scores}
                        dense_keys = sorted(vector_scores, key=vector_scores.get, reverse=True)
            except Exception as exc:
                # An empty index is valid before the first ingest; other errors must surface.
                if storage.all_document_keys():
                    raise RuntimeError("Historical vector search failed") from exc
        timings["vector_ms"] = round((monotonic() - started) * 1000)
        lexical_started = monotonic()
        query_context = {
            "order_type": field(query_text, "Order Type", "OrderType", "Order Type Failed"),
            "order_reason": order_reason,
            "release": field(query_text, "Release", "Release Version", "Software Release"),
            "account_type": field(query_text, "Account type", "Customer Segment"),
            "billing_type": field(query_text, "Type of Payment", "Billing Type"),
            "target_system": field(query_text, "Target System"),
        }
        lexical_keys = storage.lexical_keys(f"{step} {error}" if step or error else summary,
                                            min(250, max(40, top_k * 4)), error=error,
                                            order_type=query_context["order_type"],
                                            order_reason=query_context["order_reason"])
        keyword_ranks = {key: rank for rank, key in enumerate(lexical_keys, 1)}
        timings["lexical_ms"] = round((monotonic() - lexical_started) * 1000)
        # Reciprocal rank fusion combines ranks without assuming vector and text
        # search scores share a scale: score(d) = sum(1 / (60 + rank(d))).
        rrf_scores: dict[str, float] = {}
        for result_list in (dense_keys, lexical_keys):
            for rank, key in enumerate(result_list, 1):
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank)
        max_rrf = max(rrf_scores.values(), default=1.0)
        seeds = [key for key in sorted(rrf_scores, key=rrf_scores.get, reverse=True)
                 if key not in exclude_keys][:6]
        graph_started = monotonic()
        neighbors = storage.graph_neighbors(seeds, set(rrf_scores) | exclude_keys)
        timings["graph_ms"] = round((monotonic() - graph_started) * 1000)
        graph_by_key = {item["key"]: item for item in neighbors}
        for key in graph_by_key:
            rrf_scores[key] = max_rrf * 0.5
        candidates = []
        for key, rrf_score in rrf_scores.items():
            if key in exclude_keys:
                continue
            candidate = _candidate(key, step, error, query_context, settings,
                                   vector_scores.get(key, 0.0), min(1.0, rrf_score / max_rrf),
                                   keyword_ranks.get(key))
            if candidate is None:
                continue
            if key in graph_by_key:
                candidate["graph_relation"] = graph_by_key[key]["relation"]
                candidate["graph_seed"] = graph_by_key[key]["seed"]
                candidate["retrieval_origins"] = ["local", "graph"]
            candidate = rank_candidate(candidate, step, error, query_context, settings,
                                       keyword_ranks.get(key))
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=candidate_order, reverse=True)
        # Actionability is decided before the top-K cut, so stale outcome-only
        # records cannot push useful corrective evidence out of the pool.
        observed = [c for c in candidates if c.get("observed_only")]
        candidates = [c for c in candidates if not c.get("observed_only")][:top_k]
        return {"candidates": candidates,
                "observed_context": [{"key": c["key"], "url": c.get("url", ""), "score": c.get("score"),
                                      "reasons": c.get("observed_reasons", []),
                                      "evidence_class": c.get("evidence_class", "")} for c in observed[:5]],
                "strong": [c for c in candidates if c["rank_score"] >= min_score],
                "context": [c for c in candidates if c["rank_score"] < min_score],
                "best_score": max((c["score"] for c in candidates), default=0.0),
                "query_step": step, "query_error": error, "graph_neighbor_count": len(neighbors),
                "threshold": min_score, "retrieval_timings": timings}
