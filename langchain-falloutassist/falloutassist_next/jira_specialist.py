"""Jira historical-resolution agent behind the common specialist contract."""

from __future__ import annotations

from . import procedure
from .specialists import SpecialistManifest


def branch_agreement(result: dict) -> str:
    """How local and Rovo retrieval relate in the validated procedure (provenance only)."""
    options = result.get("procedure_options") or []
    if len(options) > 1:
        return "alternatives"
    if not options:
        return "none"
    history = {row["source_id"]: row for row in result.get("relevant_history") or []}
    cited = [history[key] for key in options[0]["source_ids"] if key in history]
    origins = {origin for row in cited for origin in row["origins"]}
    if not {"local", "rovo"} <= origins:
        return "single_branch"
    if len(cited) == 1 or all({"local", "rovo"} <= set(row["origins"]) for row in cited):
        return "same_ticket_both_paths"
    return "independent_sources_agree"


class JiraSuggestionSpecialist:
    manifest = SpecialistManifest(
        "jira", "Find and explain versioned Jira workarounds for matching fallout",
        False, ("search_history", "compare_resolution_versions", "draft_suggestion"),
    )

    def configured(self) -> bool:
        return True

    def invoke(self, context: dict) -> dict:
        rule = context.get("rule")
        if rule:
            # An approved rule is shown exactly as approved and labelled with its origin.
            answer = (rule.get("workaround_text") or "").strip()
            return {"specialist": "jira", "draft": {
                "decline": False, "reason": "Approved matching rule", "origin": "approved_rule",
                "steps": [{"text": answer, "source_key": f"RULE:{rule.get('id', '')}",
                           "source_excerpt": answer}]}, "trace_id": None}
        package = context.get("package")
        if not package or not package.get("sources"):
            return {"specialist": "jira", "draft": {
                "decline": True, "reason": "No strong historical match", "steps": []},
                "trace_id": None}
        # One bounded synthesis over the unified evidence package. Local and Rovo
        # provenance is kept per source instead of drafting each branch separately.
        result = procedure.run(package, context["temperature"], context["timeout"],
                               use_cache=context.get("use_cache", True))
        return {"specialist": "jira", "draft": procedure.as_draft(result), "procedure": result,
                "branch_drafts": {}, "branch_agreement": branch_agreement(result), "trace_id": None}
