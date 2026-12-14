"""Fallout-specific ranking signals ported from the 8010 retrieval pipeline."""

from __future__ import annotations

import math
import re

from .signatures import extract_error_code, normalize_instances, signature_conflicts

_TOKEN = re.compile(r"[a-z0-9]+", re.I)
_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b|\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.I)
_SF_ID = re.compile(r"\b[0-9][A-Za-z0-9]{14,17}\b")
_CODE_PREFIX = re.compile(r"^[\s*•·▪◦\-|>]*\d{1,6}\s*\|\s*")


def _tokens(value: str) -> set[str]:
    value = re.sub(r"[^\x00-\x7f]+", " ", value or "")
    value = _SF_ID.sub(" ", _DATE.sub(" ", value))
    value = re.sub(r"(?<![0-9])\d{6,}(?![0-9])", " ", value)
    value = re.sub(r"(?i)(?:order\s+id|order)\s*:\s*", " ", value)
    value = re.sub(r"[*]", " ", value)
    value = re.sub(r"\s*-\s*", " ", value)
    return {token.casefold() for token in _TOKEN.findall(value)}


def _error_signature(value: str) -> tuple[str, set[str]]:
    raw = value or ""
    code_match = re.search(r"(?i)^\s*[\[(*•·▪◦\-|>]*\s*(\d{1,6})\s*\|", raw)
    # The shared extractor also reads embedded codes ("due to error 36502- ...").
    code = code_match.group(1).upper() if code_match else extract_error_code(raw)
    message = normalize_instances(_CODE_PREFIX.sub("", raw, count=1))
    return code, _tokens(message) - {"instanceid"}


def error_similarity(query: str, candidate: str) -> tuple[float, bool]:
    """8010 error score: hard reject different explicit codes; Jaccard otherwise.

    A different Nokia fault code or failed task is a different failure even under
    the same primary code, so its similarity is capped well below any threshold.
    """
    query_code, query_tokens = _error_signature(query)
    candidate_code, candidate_tokens = _error_signature(candidate)
    if not query_code and not query_tokens:
        return 1.0, False
    if query_code and candidate_code and query_code != candidate_code:
        return 0.0, True
    if signature_conflicts(query, candidate):
        return 0.2, False
    same_code = bool(query_code) and query_code == candidate_code
    if not query_tokens and not candidate_tokens:
        return (1.0 if same_code else 0.0), False
    union = query_tokens | candidate_tokens
    score = len(query_tokens & candidate_tokens) / len(union) if union else 0.0
    if same_code:
        score = max(score, 0.6)
    return round(score, 3), False


def text_similarity(query: str, candidate: str) -> float:
    """8010 step score: token Jaccard with a subset match bonus."""
    query_tokens, candidate_tokens = _tokens(query), _tokens(candidate)
    if not query_tokens and not candidate_tokens:
        return 1.0
    if not query_tokens or not candidate_tokens:
        return 0.0
    if query_tokens <= candidate_tokens or candidate_tokens <= query_tokens:
        return 1.0
    return round(len(query_tokens & candidate_tokens) / len(query_tokens | candidate_tokens), 3)


def _order_equal(left: str, right: str) -> bool:
    left_tokens, right_tokens = _tokens(left), _tokens(right)
    return bool(left_tokens and right_tokens and
                (left_tokens <= right_tokens or right_tokens <= left_tokens))


def _description_field(description: str, label: str) -> str:
    match = re.search(
        rf"(?im)(?:^|\|)\s*\*?{re.escape(label)}\*?\s*[:|]\s*\*?([^*\n|]+)",
        description or "")
    value = match.group(1).strip() if match else ""
    return "" if value.isdigit() else value


def _resolution_table(body: str) -> dict[str, str]:
    aliases = {
        "cause": "Cause", "root cause": "Cause", "reason": "Cause",
        "solution applied": "Solution applied", "solution": "Solution applied",
        "workaround": "Solution applied", "system modified": "System modified",
        "system": "System modified", "customer action": "Customer action",
        "next step": "Customer action", "category": "Category",
    }
    empty = {"", "na", "n/a", "n.a.", "none", "-", "--", "nil"}
    values: dict[str, str] = {}
    for line in (body or "").splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [part.strip() for part in line.replace("||", "|").strip("|").split("|")]
        if len(cells) < 2 or all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells if cell):
            continue
        label = re.sub(r"[*_`]", "", cells[0]).strip().strip(":").casefold()
        canonical = aliases.get(re.sub(r"\s+", " ", label))
        if canonical and canonical not in values:
            values[canonical] = " | ".join(cells[1:]).strip()
    if len(values) < 3 or not any(value.casefold() not in empty for value in values.values()):
        return {}
    return values


def candidate_order(candidate: dict) -> tuple:
    """Sort key for ranked candidates (use with reverse=True).

    The keyword (BM25) nudge favours very short notes, so between equally
    matched failures a documented resolution outranks a terse one; the nudge
    only breaks remaining ties. A source with this exact error comes first: order
    context bonuses and penalties must not lift a neighbouring error ("Product Id is
    mandatory") above the same error under another order type ("mdn is mandatory").
    """
    hybrid = float(candidate.get("hybrid_adj", 0.0) or 0.0)
    return (float(candidate.get("error_lex") or 0.0) >= 1.0,
            round(candidate["rank_score"] - hybrid, 2),
            round(candidate.get("resolution_quality", 0.0)),
            hybrid,
            candidate.get("updated_at") or candidate.get("resolution_at", ""))


def _resolution_quality(candidate: dict) -> float:
    """8010's deterministic resolution tie-breaker, not an evidence gate."""
    if candidate.get("type") == "doc":
        return 3.0
    body = (candidate.get("comment") or "").strip()
    if not body:
        return 0.0
    score = 0.0
    table = _resolution_table(body)
    if table:
        filled = sum(bool(value.strip()) and value.strip().casefold() not in
                     {"na", "n/a", "n.a.", "none", "-", "--", "nil"}
                     for label, value in table.items()
                     if label not in {"Order Type Failed", "BAN CAN", "MSISDN", "Category"})
        score += 5.0 + min(filled, 5) * 0.4
    if "=== fix ===" in body.casefold():
        score += 5.0
    steps = len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+\S", body))
    score += min(steps, 5) * 0.6
    # Length is only a weak tie signal: a long table must not outrank a short corrective action.
    score += min(len(body) / 400.0, 1.0)
    if re.fullmatch(r"(?i)\s*(done|fixed|closing|closed|resolved|n/?a|ok)[.!]?\s*", body):
        score -= 5.0
    if len(body) < 60:
        score -= 1.0
    if candidate.get("evidence_class") in {"outcome_only", "generated", "insufficient"}:
        return min(score, 0.0) - 5.0  # No table or length bonus can lift a note without an action.
    return score


def rank_candidate(candidate: dict, query_step: str, query_error: str,
                   query_context: dict, settings: dict,
                   keyword_rank: int | None = None) -> dict | None:
    """Apply 8010 lexical, BM25, feedback, categorical and resolution tie signals.

    ``retrieval_score`` remains the upstream vector/keyword or local/Rovo RRF score;
    ``score`` becomes the deterministic step/error score, as in 8010.
    """
    result = dict(candidate)
    from .fallout_context import context_conflicts
    conflicts = context_conflicts(result, query_context)
    # A different customer segment is a related precedent (failure_relation says the same),
    # kept with a penalty and a label for review; billing type or target system differences
    # change the procedure itself and stay excluded.
    if any(reason != "Incompatible account type" for reason in conflicts):
        return None
    segment_differs = bool(conflicts)
    has_step, has_error = bool(query_step), bool(query_error)
    step_score = text_similarity(query_step, result.get("step", "")) if has_step else None
    error_score = None
    if has_error:
        error_score, gated = error_similarity(query_error, result.get("error", ""))
        if gated:
            return None

    if has_step and has_error:
        error_weight = float(settings.get("error_weight", 0.65))
        score = step_score * (1.0 - error_weight) + error_score * error_weight
    elif has_error:
        score = error_score
    elif has_step:
        score = step_score
    else:
        score = float(result.get("score", result.get("retrieval_score", 0.0)) or 0.0)
    result["score"] = round(float(score), 3)
    result["step_lex"] = step_score
    result["error_lex"] = error_score

    rank_score = result["score"]
    # 8010 applies the normalized BM25/vector RRF as a bounded additive nudge
    # after lexical rescoring. 8012 already carries that normalized fused rank.
    hybrid_adj = ((float(result.get("rrf_score", 0.0) or 0.0)
                   * float(settings.get("hybrid_weight", 0.1)))
                  if keyword_rank else 0.0)
    result["hybrid_adj"] = round(hybrid_adj, 4)
    rank_score += hybrid_adj

    feedback_net = int(result.get("feedback_net", 0) or 0)
    feedback_weight = float(settings.get("feedback_rank_weight", 0.15))
    feedback_adj = math.tanh(feedback_net / 2.0) * feedback_weight if feedback_net else 0.0
    curated = feedback_net >= int(settings.get("feedback_curate_min", 3))
    if curated:
        rank_score = max(rank_score + feedback_adj,
                         float(settings.get("min_match_score", 0.7)) + 0.001)
    else:
        rank_score += feedback_adj
    result["feedback_adj"] = round(feedback_adj, 4)
    result["curated"] = curated
    result["feedback"] = "curated" if curated else "boosted" if feedback_net > 0 else "demoted" if feedback_net < 0 else ""

    order_adj = 0.0
    if result.get("type", "ticket") == "ticket":
        order_match = float(settings.get("order_match_weight", 0.05))
        order_penalty = float(settings.get("order_mismatch_penalty", 0.12))
        for field, weight, penalty in (
                ("order_type", order_match, order_penalty),
                ("order_reason", order_match * 0.6, order_penalty * 0.6)):
            query_value = str(query_context.get(field) or "")
            candidate_value = str(result.get(field) or "")
            if not candidate_value:
                label = "Order Type" if field == "order_type" else "Order Reason"
                candidate_value = _description_field(result.get("description", ""), label)
            if query_value and candidate_value:
                order_adj += weight if _order_equal(query_value, candidate_value) else -penalty
    result["order_adj"] = round(order_adj, 4)
    rank_score += order_adj
    if segment_differs:
        # Same size as an order-type mismatch: ranks below same-segment precedents.
        rank_score -= float(settings.get("order_mismatch_penalty", 0.12))
        result["context_difference"] = ["account_type"]
    result["rank_score"] = rank_score
    # Keep the architecture's weighted reranker input calibrated to [0,1]; the
    # full 8010 rank (which can exceed 1 after bounded boosts) remains rank_score.
    result["retrieval_score"] = max(0.0, min(1.0, rank_score))
    result["resolution_quality"] = round(_resolution_quality(result), 3)
    return result
