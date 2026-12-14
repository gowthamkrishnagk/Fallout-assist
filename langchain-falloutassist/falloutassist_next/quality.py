"""Conservative, explainable source eligibility and evidence checks."""

from __future__ import annotations

import math
import re

from .redact import scrub
from .signatures import extract_error_code, normalize_instances, signature_conflicts


# Canonical forms permit tense changes, not changes of operation or polarity.
_VERBS = {
    "retry": "retry retried retrying", "retrigger": "retrigger retriggered re-trigger re-triggered",
    "create": "create created creating", "update": "update updated updating",
    "change": "change changed changing", "remove": "remove removed removing",
    "restore": "restore restored restoring", "cancel": "cancel cancelled canceled cancelling canceling",
    "provision": "provision provisioned provisioning",
    "reprovision": "reprovision reprovisioned reprovisioning re-provision re-provisioned", "activate": "activate activated activating",
    "deactivate": "deactivate deactivated deactivating", "suspend": "suspend suspended suspending",
    "resume": "resume resumed resuming", "sync": "sync synced syncing",
    "correct": "correct corrected correcting", "fix": "fix fixed fixing",
    "set": "set setting", "reset": "reset resetting", "verify": "verify verified verifying",
    "confirm": "confirm confirmed confirming", "check": "check checked checking",
    "ensure": "ensure ensured ensuring", "mark": "mark marked marking",
    "select": "select selected selecting", "delete": "delete deleted deleting",
    "configure": "configure configured configuring", "enter": "enter entered entering",
    "submit": "submit submitted submitting", "restart": "restart restarted restarting",
    "complete": "complete completed completing",
    "skip": "skip skipped skipping",
}
_CANONICAL = {form: verb for verb, forms in _VERBS.items() for form in forms.split()}
_ACTION = re.compile(r"\b(?:" + "|".join(map(re.escape, _CANONICAL)) + r")\b", re.I)
_PLACEHOLDER = re.compile(
    r"(?is)^(?:n/?a|none|done|fixed|resolved|closed|ok|completed?|"
    r"(?:completed?|retr(?:y|ied))\s+(?:the\s+)?(?:failed\s+)?step)[.! ]*$")
_ADMIN = re.compile(r"(?i)\b(?:new|another|support)\s+(?:ticket|case)\b|"
                    r"\b(?:ticket closure|automatically closed|no response)\b")
_NOISE = {"a", "an", "the", "please", "we", "have", "has", "had", "was", "were", "been"}
_LEXEMES = re.compile(r"!=|<>|<=|>=|==|[=<>!+*/&|]|(?<!\w)[+-]?\d+(?:\.\d+)*(?!\w)|"
                      r"[a-z0-9_]+(?:[./:-][a-z0-9_]+)*", re.I)
BOT_COMMENT_MARKERS = ("FA-LANGCHAIN-8012", "FA-LEGACY-8010", "FA-SUGGESTION")
PROCEDURE_VALIDATOR = "procedure-validator-v1"
SOURCE_POLICY_VERSION = "resolution-evidence-v7-skip-and-removal-outcomes"
PIPELINE_VERSION = "fallout-core-v4-mcp-only"


def is_automatic_closure(body: str, author_name: str = "", account_type: str = "") -> bool:
    return bool(re.search(r"(?is)(?:resolved for more than\s+\d+\s+days?\s+with no response|"
                          r"will now be automatically closed|automatically closed due to inactivity)", body or ""))


def is_salesforce_update_comment(body: str) -> bool:
    value = (body or "").casefold()
    return ("updated by the lcpr order fallout tickets bot" in value or
            ("update from salesforce" in value and any(marker in value for marker in (
                "orderstepid", "order step link", "pr_error_description__c",
                "lastmodifieddate", "execution log"))))


def _resolution_field(body: str, *names: str) -> tuple[bool, str]:
    lines = (body or "").splitlines()
    for name in names:
        pattern = re.compile(r"^\s*(?:\|{1,2}\s*|\*{0,2}\s*)" + re.escape(name)
                             + r"\s*\*{0,2}\s*(?:\|{1,2}|:)\s*(.*)$", re.I)
        for index, line in enumerate(lines):
            match = pattern.match(line)
            if not match:
                continue
            parts = [match.group(1).rstrip(" |")]
            for following in lines[index + 1:]:
                if re.match(r"^\s*(?:\||\*{0,2}[\w /]{2,40}\*{0,2}\s*:)", following):
                    break
                parts.append(following.rstrip(" |"))
            return True, "\n".join(parts).strip()
    return False, ""


def _markdown_section(body: str, names: str) -> str | None:
    heading = re.search(r"(?im)^(#{1,6})[ \t]+(?:" + names + r")[ \t]*#*[ \t]*$", body or "")
    if not heading:
        return None
    following = body[heading.end():]
    end = re.search(r"(?m)^#{1," + str(len(heading[1])) + r"}[ \t]+", following)
    return following[:end.start() if end else len(following)].strip()


def resolution_text(body: str) -> str:
    """Assess the solution field, not action-like words elsewhere in a table."""
    found, value = _resolution_field(body, "Solution Applied", "Resolution", "Workaround", "Fix")
    if found:
        return value
    section = _markdown_section(body, "Workaround|Procedure|Steps|Resolution|Fix")
    if section is not None:
        return section
    match = re.search(r"(?is)===\s*fix\s*===\s*(.*?)(?:===\s*end\s*===|$)", body or "")
    if match:
        return match.group(1).strip()
    return (body or "").strip()


def cancelled_ticket_diagnosis(body: str) -> str:
    """Labelled diagnosis lines from a human comment on a cancelled ticket.

    A team can record the cause and the required action before the order is
    cancelled. Only those labelled lines are kept, verbatim, so greetings and
    per-ticket identifiers stay out of the evidence. Empty when the comment has
    no cause with an accompanying action.
    """
    def labelled(name: str) -> str:
        # The first paragraph only; a trailing signature is not part of the field.
        return re.split(r"\n\s*\n", _resolution_field(body, name)[1])[0].strip()
    cause = labelled("Cause")
    actions = [(name, labelled(name)) for name in ("Solution Applied", "Customer Action", "Nokia action")]
    # Status notes such as "Orders and line reviewed" are not actions.
    actions = [(name, value) for name, value in actions
               if value and not resolution_is_placeholder(value) and _ACTION.search(value)]
    if not cause or resolution_is_placeholder(cause) or not actions:
        return ""
    return "\n".join([f"Cause: {cause}", *(f"{name}: {value}" for name, value in actions)])


def resolution_is_placeholder(value: str) -> bool:
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", line).strip()
             for line in (value or "").splitlines() if line.strip()]
    return not lines or all(_PLACEHOLDER.fullmatch(line) for line in lines)


_SOP_LABEL = re.compile(r"(?im)^[ \t]*(?:workaround(?:[ \t]+steps?)?(?:[ \t]+to[ \t]+fix)?|wa|resolution[ \t]+steps)"
                        r"[ \t]*:[ \t]*(.*)$")
_SOP_STOP = re.compile(r"(?im)^[ \t]*(?:-{5,}|(?:order[ \t]+type|order[ \t]+reason|error[ \t]+(?:description|reason)|"
                       r"failed[ \t]+step|step[ \t]+name|rca|segment|wa|workaround[\w \t]*)[ \t]*:)")


def doc_procedure(body: str, step: str = "") -> str:
    """The SOP action lines for this failed step.

    Converted SOPs mark actions with labels ("Workaround Steps:", "Workaround to fix:",
    "WA:") rather than headings, and one SOP often holds several scenarios. The section
    whose preceding lines name this failed step is chosen; otherwise the first one.
    Without a labelled section the ordinary resolution evidence applies.
    """
    body = body or ""
    sections = []
    for label in _SOP_LABEL.finditer(body):
        rest = body[label.end():]
        stop = _SOP_STOP.search(rest)
        text = "\n".join(line.strip() for line in (label.group(1) + rest[:stop.start() if stop else len(rest)]).splitlines()
                         if line.strip() and not re.fullmatch(r"[-_=\s]+", line))
        if _ACTION.search(text):
            sections.append((body[max(0, label.start() - 700):label.start()], text))
    if not sections:
        return resolution_evidence(body)
    wanted = _failure_text(step)
    for before, text in sections:
        if wanted and wanted in _failure_text(before):
            return text
    return sections[0][1]


def resolution_evidence(body: str) -> str:
    solution = resolution_text(body)
    _, customer_action = _resolution_field(body, "Customer Action")
    preconditions = _markdown_section(body, "Preconditions|Prerequisites")
    # Outcomes such as Fixed/NA are not action clauses or procedure differences.
    if (resolution_is_placeholder(customer_action) or not _ACTION.search(customer_action)
            or customer_action in solution):
        customer_action = ""
    return "\n".join(part for part in (preconditions, solution, customer_action) if part)


def _tokens(value: str) -> list[str]:
    value = re.sub(r"(?i)\b(can't|cannot)\b", "can not", value or "")
    value = re.sub(r"(?i)n't\b", " not", value)
    return [_CANONICAL.get(word.casefold(), word) for word in _LEXEMES.findall(value)
            if word.casefold() not in _NOISE]


def _clauses(value: str) -> list[str]:
    # Numbering and bullet markers (SOPs often use ">") are layout, not action words.
    value = re.sub(r"(?m)^\s*(?:\d+[.)]|[-*•>]+)\s*", "", value or "")
    return [part.strip() for part in re.split(
        r"[;\n]+|(?<=[.!?])\s+|\s+(?:and\s+)?then\s+|\s+and\s+(?=" + _ACTION.pattern + ")",
        value, flags=re.I) if part.strip()]


QUALITY_POLICY_VERSION = "evidence-class-v2"
# A note that only reports a state ("Order already activated", "Order was already
# cancelled in Salesforce", "NA order cancelled") records an outcome, not an action.
_STATUS_ONLY = re.compile(
    r"(?is)\s*(?:n/?a[\s,.-]+)?(?:the\s+)?(?:(?:order|line|subscription|account|ticket|request|step|sim|it)\s+)?"
    r"(?:(?:is|was|were|has\s+been|had\s+been|got)\s+)?(?:already\s+)?"
    r"(?:activated|completed|resolved|closed|cancell?ed|canceled|processed|fulfilled|"
    r"deleted|removed|disconnected|suspended|deactivated)"
    r"(?:\s+(?:already|successfully))?"
    r"(?:\s+(?:in|on|at|by)\s+(?:salesforce|sf|aria|matrixx|nokia|the\s+system))?[.!\s]*")
_DESTRUCTIVE = {"cancel", "delete", "remove", "deactivate", "suspend"}
# A recorded diagnosis that made a destructive action right for that past order.
_DIAGNOSIS = re.compile(r"(?i)\b(incorrect|wrong|invalid|duplicate|duplicated)\s+(?:[\w-]+\s+){0,3}order\b|"
                        r"\border\s+(?:was\s+)?(?:raised|placed|created)\s+(?:by\s+)?(?:mistake|in\s+error)\b|"
                        r"\b(?:not\s+required|raised\s+by\s+mistake)\b")


def evidence_class(source_type: str, meta: dict, body: str) -> dict:
    """What kind of evidence a resolution is, separately from its quality tier.

    actionable            corrective action recorded by a person
    conditional_action    a destructive action justified by a recorded diagnosis;
                          reusable only once the same diagnosis is confirmed here
    human_adopted         a person recorded adopting an earlier automated suggestion;
                          a documented human action, not independent proof of success
    outcome_only          a state report with no action ("already activated")
    generated             automated or administrative activity, not resolution evidence
    insufficient          no clear action
    """
    if source_type == "doc":
        return {"evidence_class": "actionable", "conditions": [], "destructive": False}
    solution = resolution_text(body)
    if is_automatic_closure(body) or is_salesforce_update_comment(body) or any(
            marker in (body or "") for marker in BOT_COMMENT_MARKERS):
        return {"evidence_class": "generated", "conditions": [], "destructive": False}
    if _STATUS_ONLY.fullmatch(solution or ""):
        return {"evidence_class": "outcome_only", "conditions": [], "destructive": False}
    text = cancelled_ticket_diagnosis(body) or resolution_evidence(body) or solution
    whole = f"{body or ''}"
    verbs = {_CANONICAL[match.group().casefold()] for match in _ACTION.finditer(text)}
    destructive = bool(verbs & _DESTRUCTIVE) or bool(re.search(r"(?i)-\s*cancell?ed\b|\bdisconnect", text))
    diagnosis = _DIAGNOSIS.search(whole)
    if destructive and diagnosis:
        kind = (diagnosis.group(1) or "").casefold()
        state = ("a duplicate" if kind.startswith("duplicat") else
                 "not required" if not kind else "incorrect")
        noun = next((noun for verb, noun in (("cancel", "cancellation"), ("delete", "deletion"),
                                             ("remove", "removal"), ("deactivate", "deactivation"),
                                             ("suspend", "suspension")) if verb in verbs), "cancellation")
        return {"evidence_class": "conditional_action", "destructive": True,
                "conditions": [f"Confirm the order is {state} before considering {noun}"]}
    if meta.get("human_adopted_suggestion") or meta.get("repeats_automated_suggestion"):
        return {"evidence_class": "human_adopted", "conditions": [], "destructive": destructive}
    if not verbs:
        return {"evidence_class": "insufficient", "conditions": [], "destructive": False}
    return {"evidence_class": "actionable", "conditions": [], "destructive": destructive}


def source_quality(source_type: str, meta: dict, body: str) -> tuple[str, list[str]]:
    """An automatic evidence assessment; never human approval or fix probability."""
    if source_type == "doc":
        from .okf import ineligibility
        blocked = ineligibility(meta.get("okf"))
        if blocked:
            return "low", blocked
    solution = resolution_text(body)
    if _STATUS_ONLY.fullmatch(solution or ""):
        return "low", ["Outcome-only note does not document a corrective action"]
    table_status = str((meta.get("okf") or {}).get("source_table_status", "")).strip().casefold()
    if "source_table_status" in (meta.get("okf") or {}) and table_status != "usable":
        return "low", ["Source SOP table status does not permit recommendations"]
    reasons = []
    if (is_automatic_closure(body) or is_salesforce_update_comment(body)
            or any(marker in (body or "") for marker in BOT_COMMENT_MARKERS)):
        return "low", ["Administrative or generated activity is not resolution evidence"]
    if not (meta.get("step") or "").strip():
        reasons.append("Missing failed step")
    if not (meta.get("error") or "").strip():
        reasons.append("Missing error details")
    if (not reasons and meta.get("resolution_attribution") == "assignee" and
            re.fullmatch(r"(?i)\s*(?:retried|reprocessed|retriggered|re-triggered|resubmitted)(?:\s+(?:the\s+)?(?:failed\s+)?(?:step|order))?[.!\s]*", solution)):
        return "medium", ["Assignee recorded a retry action; verify prerequisites before reuse"]
    if resolution_is_placeholder(solution) or len(solution) < 20:
        return "low", [*reasons, "Resolution is empty or too vague"]
    if _ADMIN.search(solution) or not _ACTION.search(solution):
        return "low", [*reasons, "No clear corrective action in resolution"]
    clauses = _clauses(solution)
    # Require a named action with a substantive object; numbering adds no quality.
    diagnostic = {"verify", "confirm", "check", "ensure", "mark", "fix"}
    corrective = any(len(_tokens(clause)) >= 4 and any(
        _CANONICAL[match.group().casefold()] not in diagnostic for match in _ACTION.finditer(clause))
        for clause in clauses)
    clear = corrective and all(_ACTION.search(clause) and not clause.rstrip().endswith("?")
                               for clause in clauses)
    if source_type == "doc" and meta.get("chunk_count", 1) > 1:
        return "medium", [*reasons, "Passage belongs to a longer document; verify the complete procedure"]
    if meta.get("human_adopted_suggestion") or meta.get("repeats_automated_suggestion"):
        if not reasons and clear:
            return "high", ["Human resolution adopts the earlier suggested corrective action"]
        reasons.append("Human resolution adopts the earlier suggested workaround")
    if not reasons and clear:
        return "high", ["Automatically assessed: failure context and specific corrective actions present"]
    return "medium", [*reasons, "Resolution requires clarification or additional failure context"]


def clean_excerpt(value: str) -> str:
    return " ".join((value or "").split())


def evidence_quote_is_present(quote: str, body: str) -> bool:
    quote_clean = clean_excerpt(quote)
    return len(quote_clean) >= 12 and quote_clean in clean_excerpt(body)


def step_is_supported(text: str, quote: str) -> bool:
    """Allow faithful action clauses and tense changes; ambiguous rewrites need review.

    Token overlap cannot prove support. Retain objects, values, negation and
    conditions, and do not extract an operation name from a retry instruction.
    """
    if not text or len(text) > 800 or not quote or len(quote) > 12000:
        return False
    proposed = _clauses(text)
    quoted = _clauses(quote)
    if not proposed or not _ACTION.search(text):
        return False
    # Splitting must not discard a condition/negation shared by several clauses.
    # Compare whole clauses below. Each condition remains attached to its action;
    # an unrelated condition elsewhere in the procedure need not be repeated in
    # every displayed step. draft_support_reasons checks ordered coverage too.
    positions = []
    for action in proposed:
        matches = [index for index, evidence in enumerate(quoted) if _tokens(action) == _tokens(evidence)]
        if not matches:
            return False
        positions.append(matches[0])
    return positions == sorted(positions)


_AUX = r"(?:was|were|is|are|got|has\s+been|have\s+been|had\s+been)"
_OUTCOME = re.compile(r"(?i)^(?:the\s+)?(?:order|line|issue|step|ticket|request|sim|activation|account|it)\b"
                      r"(?:\s+[\w-]+){0,3}?\s+(?:" + _AUX + r"\s+)?(?:successfully\s+)?"
                      r"(?:activated|completed|resolved|fixed|closed|successful)\b")
_CAUSE = re.compile(r"(?i)^(?:root\s+cause\b|(?:the\s+)?(?:issue|error|failure|problem)\s+(?:occurred|"
                    r"happened|arose|(?:was|is)\s+(?:caused|due)))")
_PASSIVE = re.compile(r"(?is)^(?P<subject>.+?)\s+" + _AUX + r"\s+(?:successfully\s+)?(?P<verb>[a-z-]+)\b(?P<rest>.*)$")
_SPLIT_ACTIONS = re.compile(r"(,\s*(?:and\s+)?|\s+and\s+|\s*/\s*)")


# Display-only tense pairs. They do not widen the evidence gate's action vocabulary.
_DISPLAY_PAST = {past: base for base, past in (
    ("place", "placed"), ("move", "moved"), ("assign", "assigned"), ("release", "released"),
    ("add", "added"), ("raise", "raised"), ("escalate", "escalated"), ("request", "requested"),
    ("skip", "skipped"), ("process", "processed"), ("reprocess", "reprocessed"),
    ("trigger", "triggered"), ("clean", "cleaned"), ("close", "closed"), ("free", "freed"),
    ("link", "linked"), ("replace", "replaced"), ("push", "pushed"),
    ("regenerate", "regenerated"), ("recreate", "recreated"), ("refresh", "refreshed"),
    ("unblock", "unblocked"), ("block", "blocked"), ("apply", "applied"), ("swap", "swapped"),
    ("map", "mapped"), ("modify", "modified"), ("edit", "edited"), ("upgrade", "upgraded"),
    ("downgrade", "downgraded"), ("reserve", "reserved"), ("populate", "populated"),
    ("migrate", "migrated"), ("attach", "attached"), ("detach", "detached"), ("open", "opened"))}


def _past_action(word: str) -> str:
    form = word.casefold()
    if not form.endswith("ed"):
        return ""
    return _CANONICAL.get(form) or _DISPLAY_PAST.get(form, "")


def _as_instruction(part: str, first: bool) -> str:
    """Turn one past-tense action into an instruction with the same words."""
    body = re.sub(r"(?i)^(?:(?:i|we)\s+)?(?:(?:have|has|had)\s+)?", "", part.strip())
    head = re.match(r"([A-Za-z-]+)(.*)$", body, re.S)
    verb = _past_action(head.group(1)) if head else ""
    if verb:
        result = verb + head.group(2)
    else:
        passive = _PASSIVE.match(body)
        verb = _past_action(passive.group("verb")) if passive else ""
        if not verb or _ACTION.search(passive.group("subject")):
            return part
        subject = re.sub(r"(?i)^the\b", "the", passive.group("subject"))
        result = f"{verb} {subject}{passive.group('rest')}"
    return (result[:1].upper() if first else result[:1].lower()) + result[1:]


def _same_words_moved_verbs(new: str, old: str) -> bool:
    """Only verb tense and verb position may change; every other word keeps its order."""
    drop = {"i", "successfully"}
    display = {**{base: base for base in _DISPLAY_PAST.values()}, **_DISPLAY_PAST}
    canonical = lambda value: [display.get(token.casefold(), token) for token in _tokens(value)
                               if token.casefold() not in drop]
    left, right = canonical(new), canonical(old)
    verbs = set(_VERBS) | set(_DISPLAY_PAST.values())
    return ([t for t in left if t in verbs] == [t for t in right if t in verbs]
            and [t for t in left if t not in verbs] == [t for t in right if t not in verbs])


def instruction_view(texts: list[str]) -> tuple[list[str], list[str], list[str]]:
    """Present validated historical steps as instructions, with outcomes and causes kept apart."""
    instructions, outcomes, causes = [], [], []
    for text in texts:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+|;\s*", text or ""):
            sentence = " ".join(sentence.split()).strip()
            if not sentence:
                continue
            if _CAUSE.match(sentence):
                causes.append(sentence)
                continue
            if _OUTCOME.match(sentence):
                outcomes.append(sentence)
                continue
            parts = _SPLIT_ACTIONS.split(sentence)
            rewritten = "".join(part if index % 2 else _as_instruction(part, index == 0)
                                for index, part in enumerate(parts))
            # A half-converted sentence reads worse than the original note.
            mixed = any(_past_action(word) for word in re.findall(r"[A-Za-z-]+", rewritten))
            instructions.append(rewritten if not mixed and _same_words_moved_verbs(rewritten, sentence)
                                else sentence)
    # Outcome and cause sentences never move back into the instruction list, even when
    # nothing else is left; the caller shows them as historical observations.
    return instructions, outcomes, causes


# Operations by meaning, for risk labels. A step name is an object, not the action
# being taken: "Retry the Cancel Installment in Aria step" retries a step, but that
# step itself performs a cancellation when it runs.
_DESTRUCTIVE_WORDS = re.compile(r"(?i)\b(cancel\w*|delet\w*|remov\w*|deactivat\w*|suspend\w*|disconnect\w*|terminat\w*)")
# A step name is a run of capitalized words that may contain short connectors
# ("Cancel Installment in Aria", "Order Delivery via BlueIQ").
_STEP_NAME = re.compile(r"""(?x)(?:\bthe\s+)?(?:failed\s+)?["'“]?
    ([A-Z][\w()/&-]*(?:\s+(?:(?:in|of|for|with|to|via|and|on|from)\s+)?[A-Z][\w()/&-]*){0,9})["'”]?\s+step\b""")
_RERUN = {"retry", "retrigger", "resume", "restart", "process", "reprocess", "trigger", "submit", "push"}
_BYPASS = {"complete", "mark", "skip", "close"}


def _operation_words(text: str) -> list[str]:
    forms = {**_CANONICAL, **_DISPLAY_PAST, **{base: base for base in _DISPLAY_PAST.values()},
             "rerun": "retry", "re-run": "retry", "rerunning": "retry", "skipping": "skip"}
    return [forms[word.casefold()] for word in re.findall(r"[A-Za-z][A-Za-z-]*", text or "")
            if word.casefold() in forms]


def action_risks(text: str) -> list[dict]:
    """Risks of one proposed action, classified by what it does.

    destructive          the action itself cancels, deletes, removes, deactivates or suspends
    destructive_step     the action re-runs a workflow step whose own operation is destructive
    workflow_bypass      the action completes, marks or skips a step instead of running it
    """
    names = [match.group(1) for match in _STEP_NAME.finditer(text or "")]
    outside = _STEP_NAME.sub(" step ", text or "")
    operations = set(_operation_words(outside))
    risks = []
    destructive = operations & _DESTRUCTIVE
    if destructive or re.search(r"(?i)\bdisconnect|\bterminat", outside):
        verb = sorted(destructive)[0] if destructive else "disconnect"
        risks.append({"kind": "destructive", "operation": verb,
                      "text": f"This action performs a {verb} operation; confirm it is wanted for this order."})
    if operations & _RERUN:
        for name in names:
            found = _DESTRUCTIVE_WORDS.search(name)
            if found:
                risks.append({"kind": "destructive_step", "step": " ".join(name.split()),
                              "text": f"Re-running the “{' '.join(name.split())}” step performs its "
                                      f"{found.group(1).casefold()} operation; confirm it should run."})
                break
    if operations & _BYPASS and re.search(r"(?i)\bstep\b", text or ""):
        risks.append({"kind": "workflow_bypass",
                      "text": "Completing or marking a step without running it skips that step's operation; "
                              "confirm the operation is not needed."})
    return risks


def _failure_text(value: str) -> str:
    # Only recognized instance identifiers and timestamps are interchangeable.
    value = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
                   r"(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b", " timestamp ", value or "")
    value = re.sub(r"\b[A-Fa-f0-9]{8}-(?:[A-Fa-f0-9]{4}-){3}[A-Fa-f0-9]{12}\b", " instanceid ", value)
    value = re.sub(r"(?i)\b(orderid|requestid|correlationid|executionid|externalid|"
                   r"accountid|enrollmentid|msisdn|imei|iccid)\s*[:=]\s*[\w-]+",
                   r"\1=instanceid", value)
    # Preserve word order, negation, technical values and unlabelled numbers.
    return " ".join(_LEXEMES.findall(value.casefold()))


def _failure_error_text(value: str) -> str:
    """Remove identified per-ticket values before comparing failure messages.

    8010 removes long numbers during ranking. Here we limit removal to known
    identifier fields, so error codes and unlabelled technical values remain
    available to the evidence gate.
    """
    # The same normalization feeds ranking (domain_ranking) and ingestion signatures.
    return _failure_text(normalize_instances(value))


def context_value_matches(name: str, actual: str, historical: str) -> bool:
    """Does the current order context satisfy a source's restriction?

    SOPs list every order type or reason they cover ("Cancel Insurance, Change Plan");
    a list matches any one of its values. Order types keep explicit aliases only, so
    operation and subtype distinctions are preserved.
    """
    aliases = {f"{kind} order": kind for kind in ("change", "sales", "add", "disconnect")}
    def canonical(value: str) -> str:
        value = value.strip()
        return _failure_text(aliases.get(value.casefold(), value) if name == "order_type" else value)
    allowed = {canonical(part) for part in re.split(r"\s*(?:,|/|;|\bor\b)\s*", historical) if part.strip()}
    return canonical(actual) in allowed


def failure_relation(query_step: str, query_error: str, source: dict,
                     query_context: dict | None = None) -> str:
    """'same' failure, a 'related' variant worth reviewing, or '' for a different failure.

    The step and error must always match. A step that only extends the other ("Nokia IMSI
    Changeover PD" / "... PD DESIM for SES") or a different order type, order reason or
    customer segment is related: 8010 treats these as small score nudges, so the fix is
    still shown, but only for review. A different release, billing type or target system
    changes the procedure itself and is a different failure.
    """
    if not all((query_step, query_error, source.get("step"), source.get("error"))):
        return ""
    query_code, source_code = extract_error_code(query_error), extract_error_code(source["error"])
    if (query_code or source_code) and query_code != source_code:
        return ""
    if signature_conflicts(query_error, source["error"]):
        return ""
    # A shared HTTP/error code alone never proves the message has the same meaning.
    if _failure_error_text(query_error) != _failure_error_text(source["error"]):
        return ""
    mine, theirs = _failure_text(query_step).split(), _failure_text(source["step"]).split()
    related = mine != theirs
    if related:
        # One step extends the other at either end: "... PD DESIM for SES" or "(Suspend) ...".
        short, longer = sorted((mine, theirs), key=len)
        if len(short) < 3 or short not in (longer[:len(short)], longer[-len(short):]):
            return ""
    context = query_context or {}
    from .fallout_context import context_conflicts
    conflicts = context_conflicts(source, context)
    if any(reason != "Incompatible account type" for reason in conflicts):
        return ""
    related = related or bool(conflicts)
    for name in ("order_type", "order_reason", "release"):
        actual, historical = context.get(name) or "", source.get(name) or ""
        if historical and not context_value_matches(name, actual, historical):
            if name == "release":
                return ""
            related = True
    return "related" if related else "same"


def same_failure(query_step: str, query_error: str, source: dict,
                 query_context: dict | None = None) -> bool:
    return failure_relation(query_step, query_error, source, query_context) == "same"


def resolution_quality(candidate: dict) -> float:
    """8010's LLM-free ranking of how usable a resolution is, used to break ties.

    The team's table and the === FIX === block rank first, then ordered steps and
    substance; bare closers and copied chatter (links, slash chains) rank last.
    """
    if candidate.get("type") == "doc":
        return 3.0
    body = (candidate.get("comment") or "").strip()
    if not body:
        return 0.0
    score = 0.0
    if re.search(r"(?im)^\s*\|{1,2}\s*solution\s+applied\s*\|", body):
        rows = re.findall(r"(?im)^\s*\|{1,2}\s*(cause|solution applied|system modified|customer action|category)"
                          r"\s*\|{1,2}\s*([^|\n]*)", body)
        score += 5.0 + min(sum(1 for _, value in rows if value.strip() not in {"", "NA", "N/A", "na"}), 5) * 0.4
    if "=== fix ===" in body.lower():
        score += 5.0
    score += min(len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•])\s+\S", body)), 5) * 0.6
    # Length is only a weak tie signal: a long table must not outrank a short corrective action.
    score += min(len(body) / 400.0, 1.0)
    if re.fullmatch(r"(?i)\s*(done|fixed|closing|closed|resolved|n/?a|ok)[.!]?\s*", body):
        score -= 5.0
    if len(body) < 60 and not _ACTION.search(body):
        score -= 1.0  # A terse note; a short named action is not penalised.
    if noisy_resolution(resolution_evidence(body)):
        score -= 2.0
    if candidate.get("evidence_class") in {"outcome_only", "generated", "insufficient"}:
        return min(score, 0.0) - 5.0  # No table or length bonus can lift a note without an action.
    return score


def noisy_resolution(text: str) -> bool:
    """Copied chatter that reads badly as fix steps: links, slash chains, sign-offs."""
    text = text or ""
    return bool(re.search(r"https?://", text)
                or len(re.findall(r"\s/|/\s", text)) >= 2
                or re.search(r"\bit\s+will\s+work\b|\bkindly\b|\bthanks?\b", text, re.I))


def applicability_matches(source: dict, context: dict) -> bool:
    """Known source restrictions require matching current context, including release."""
    from .fallout_context import context_conflicts
    if context_conflicts(source, context):
        return False
    for name in ("order_type", "order_reason", "release"):
        actual, historical = context.get(name) or "", source.get(name) or ""
        if historical and not context_value_matches(name, actual, historical):
            return False
    return True


def routing_source_quality(candidate: dict, step: str, error: str, context: dict | None,
                           min_relevance: float) -> tuple[str, list[str]]:
    """Source-level routing proof, independent of normalized retrieval scores."""
    from urllib.parse import urlsplit
    key = candidate.get("key") or ""
    url = urlsplit(candidate.get("url") or "")
    if not key or url.scheme not in {"http", "https"} or not url.netloc:
        return "low", ["Source identity or URL is missing"]
    if not same_failure(step, error, candidate, context):
        return "medium", ["Failure or applicability context does not match"]
    if any(candidate.get(name) and not (context or {}).get(name) for name in ("account_type", "billing_type")):
        return "medium", ["Business context needed to confirm source applicability is missing"]
    score = candidate.get("llm_score")
    if (candidate.get("relevance_verified") is not True or isinstance(score, bool)
            or not isinstance(score, (float, int)) or not math.isfinite(score)
            or not min_relevance <= score <= 1):
        return "low", ["A successful real reranker assessment above the routing threshold is missing"]
    tier, reasons = source_quality(candidate.get("type", "ticket"), candidate,
                                   candidate.get("comment", ""))
    if tier != "high":
        return tier, reasons
    if (candidate.get("feedback_net", 0) < 0
            or candidate.get("automated_failures", 0) > candidate.get("automated_successes", 0)):
        return "medium", ["Feedback or verified outcomes do not support this procedure"]
    return "high", ["Applicable actionable source with verified relevance and traceable evidence"]


def procedure_identity(candidate: dict) -> tuple:
    """Preserve action order, technical values and qualifiers when checking agreement."""
    return tuple(tuple(_tokens(clause)) for clause in _clauses(
        resolution_evidence(candidate.get("comment", ""))))


def distinct_procedures(candidates: list[dict], limit: int, per_procedure: int = 2) -> list[dict]:
    """Keep rank order but stop one repeated procedure from taking every slot.

    Up to ``per_procedure`` sources with the same procedure are kept (a primary and a
    corroborating source); further repeats are recorded on the first as
    ``same_procedure_sources`` so a different supported alternative can still be shown.
    """
    kept: list[dict] = []
    first: dict[tuple, dict] = {}
    count: dict[tuple, int] = {}
    for candidate in candidates:
        identity = procedure_identity(candidate)
        if identity and count.get(identity, 0) >= per_procedure:
            first[identity].setdefault("same_procedure_sources", []).append(candidate.get("key") or "")
            continue
        if len(kept) >= limit:
            continue
        kept.append(candidate)
        if identity:
            first.setdefault(identity, candidate)
            count[identity] = count.get(identity, 0) + 1
    return kept


_FILLER = {"then", "and", "again", "it", "is", "to", "for", "of", "in", "on"}


def _normalized_procedure(identity: tuple) -> tuple:
    """Deterministic, safe equivalence only: tense (via _tokens), articles and filler
    words. Verbs, objects, values, negation and order are kept, so "retry" never
    equals "mark complete" and "verify cancellation" never equals "cancel"."""
    return tuple(clause for clause in (tuple(word.casefold() for word in tokens if word.casefold() not in _FILLER)
                                       for tokens in identity) if clause)


def _is_ordered_subset(short: tuple, long: tuple) -> bool:
    position = 0
    for clause in short:
        try:
            position = long.index(clause, position) + 1
        except ValueError:
            return False
    return True


def _polarity_conflict(left: tuple, right: tuple) -> bool:
    for a in left:
        for b in right:
            if (bool(set(a) & {"not", "never"}) != bool(set(b) & {"not", "never"})
                    and tuple(w for w in a if w not in {"do", "not", "never"}) ==
                    tuple(w for w in b if w not in {"do", "not", "never"})):
                return True
    return False


def procedure_relationship(left: tuple, right: tuple) -> str:
    """equivalent | compatible_extra_detail | contradictory | alternative."""
    a, b = _normalized_procedure(left), _normalized_procedure(right)
    if a == b:
        return "equivalent"
    if _polarity_conflict(a, b):
        return "contradictory"
    short, long = sorted((a, b), key=len)
    if short and _is_ordered_subset(short, long):
        # The longer one adds steps (often a prerequisite); it must be kept, not dropped.
        return "compatible_extra_detail"
    return "alternative"


def assess_routing_evidence(candidates: list[dict], step: str, error: str,
                            context: dict, settings: dict) -> dict:
    """Group eligible procedures and explain how they relate.

    Equivalent wording or one procedure extending another in order is agreement; the
    most complete version is the reference so no prerequisite is lost. Different
    procedures are labelled alternatives for a person to choose between; they are
    never merged. An explicit polarity reversal is a contradiction.
    """
    eligible = {candidate["key"]: candidate for candidate in candidates
                if routing_source_quality(candidate, step, error, context,
                                          settings["routing_min_llm_relevance"])[0] == "high"}
    groups: list[dict] = []
    for key, candidate in eligible.items():
        identity = procedure_identity(candidate)
        for group in groups:
            relation = procedure_relationship(group["identity"], identity)
            if relation in {"equivalent", "compatible_extra_detail"}:
                group["keys"].append(key)
                group["relation"] = relation if group["relation"] == "equivalent" else group["relation"]
                if len(_normalized_procedure(identity)) > len(_normalized_procedure(group["identity"])):
                    group.update(identity=identity, reference=key)
                break
        else:
            groups.append({"identity": identity, "keys": [key], "reference": key, "relation": "equivalent"})
    conflicting = any(procedure_relationship(left["identity"], right["identity"]) == "contradictory"
                      for index, left in enumerate(groups) for right in groups[index + 1:])
    different = len(groups) > 1
    agreement = ("contradictory" if conflicting else "alternatives" if different else
                 "insufficient" if not groups else
                 "compatible_extra_detail" if groups[0]["relation"] == "compatible_extra_detail" else "equivalent")
    sufficient = len(eligible) >= settings["routing_min_sources"] and not different
    options = [{"label": chr(65 + index), "source_keys": group["keys"], "reference_source": group["reference"],
                "first_action": (_clauses(resolution_evidence(eligible[group["reference"]].get("comment", "")))
                                 or [""])[0][:200]}
               for index, group in enumerate(groups[:5])]
    return {"sufficient": sufficient, "eligible_source_keys": sorted(eligible),
            "conflicting": conflicting, "status": "sufficient" if sufficient else
            "conflicting" if conflicting else "ambiguous" if different else "empty" if not candidates else "weak",
            "procedure_agreement": agreement, "procedure_options": options if different else [],
            "reference_source": groups[0]["reference"] if len(groups) == 1 else "",
            "reason": ("Applicable source evidence passed the routing rule" +
                       ("; the most complete procedure is the reference" if agreement == "compatible_extra_detail" else "")
                       if sufficient else
                       "Historical actions contain an explicit polarity conflict" if conflicting else
                       "Historical sources give different procedures; choose an option after checking its prerequisites"
                       if different else
                       "No usable matches" if not candidates else "Evidence does not meet the routing rule")}


def candidate_quality(candidate: dict, min_score: float, source_tiers: dict[str, str],
                      query_step: str, query_error: str,
                      query_context: dict | None = None,
                      routing_policy: dict | None = None) -> tuple[str, list[str]]:
    if routing_policy is not None:
        return routing_source_quality(candidate, query_step, query_error, query_context,
                                      routing_policy["min_relevance"])
    if not same_failure(query_step, query_error, candidate, query_context):
        return "medium", ["Historical source does not match the failed step, error and applicability context"]
    score = candidate.get("score")
    if (isinstance(score, bool) or not isinstance(score, (int, float))
            or not math.isfinite(score) or not min_score <= score <= 1):
        return "low", ["Best raw historical match is below the posting threshold"]
    key = candidate.get("key") or candidate.get("filename") or ""
    # Reassess actual evidence so stale source tiers cannot authorize a fix.
    assessed, _ = source_quality(candidate.get("type", "ticket"), candidate,
                                 candidate.get("comment", ""))
    tier = source_tiers.get(key, "low")
    if "low" in (tier, assessed):
        return "low", ["Historical resolution has low source quality"]
    if tier != "high" or assessed != "high":
        return "medium", ["Historical resolution needs clearer corrective evidence"]
    if int(candidate.get("feedback_net") or 0) < 0:
        return "medium", ["Source has negative feedback for this failure"]
    if int(candidate.get("automated_failures", 0)) > int(candidate.get("automated_successes", 0)):
        return "medium", ["Verified automated failures exceed successes for this workaround version"]
    return "high", ["Applicable source with automatically assessed corrective evidence"]


def prioritize_candidates(candidates: list[dict], min_score: float, source_tiers: dict[str, str],
                          query_step: str, query_error: str,
                          query_context: dict | None = None,
                          routing_policy: dict | None = None) -> list[dict]:
    """Keep rank order within eligibility groups, before the drafting shortlist is cut."""
    def priority(candidate: dict) -> tuple[bool, bool, bool]:
        tier, reasons = candidate_quality(candidate, min_score, source_tiers,
                                         query_step, query_error, query_context, routing_policy)
        candidate["eligibility_tier"] = tier
        candidate["eligibility_reasons"] = reasons
        relation = failure_relation(query_step, query_error, candidate, query_context)
        # Within a group, equally strong matches keep the reranker's relevance order;
        # only true ties use 8010's order: better-written resolution, then most recent.
        strength = candidate.get("composite_score", candidate.get("score"))
        strength = round(strength, 2) if isinstance(strength, (int, float)) and not isinstance(strength, bool) else 0
        relevance = candidate.get("llm_score")
        relevance = round(relevance, 1) if isinstance(relevance, (int, float)) and not isinstance(relevance, bool) else 0
        return (tier == "high", relation == "same", bool(relation), tier != "low", strength, relevance,
                round(resolution_quality(candidate)), str(candidate.get("resolution_at") or ""))
    return sorted(candidates, key=priority, reverse=True)


def preserve_supporting_sources(original: dict, revised: dict) -> dict:
    """A supervisor rewrite cannot silently drop evidence for a retained action."""
    for step in revised.get("steps") or []:
        supports = list(step.get("supporting_sources") or [])
        for previous in original.get("steps") or []:
            if (step.get("source_key") == previous.get("source_key")
                    and _tokens(step.get("text", "")) == _tokens(previous.get("text", ""))):
                for citation in previous.get("supporting_sources") or []:
                    if citation not in supports:
                        supports.append(citation)
        step["supporting_sources"] = supports
    return revised


def draft_support_reasons(candidates: list[dict], draft: dict) -> list[str]:
    """Validate action fidelity independently of a source's confidence tier."""
    if draft.get("validated_by") == PROCEDURE_VALIDATOR:
        # Synthesized procedures were validated step by step against the evidence package
        # (procedure.validate); a supervisor rewrite drops this marker and is rechecked here.
        allowed = {(c.get("key") or c.get("filename") or "") for c in candidates}
        if any(citation.get("source_key") not in allowed for step in draft.get("steps", [])
               for citation in [step, *step.get("supporting_sources", [])]):
            return ["A drafted step cites a source outside the selected candidates"]
        return list(draft.get("validation_issues") or [])
    allowed = {(c.get("key") or c.get("filename") or ""): c for c in candidates}
    last_position: dict[str, int] = {}
    used_positions: dict[str, set[int]] = {}
    for step in draft.get("steps", []):
        step_positions: dict[str, set[int]] = {}
        citations = [step, *step.get("supporting_sources", [])]
        for citation in citations:
            key = citation.get("source_key", "")
            source = allowed.get(key)
            if source is None:
                return ["A drafted step cites a source outside the selected candidates"]
            evidence = scrub(doc_procedure(source.get("comment", ""), source.get("step", ""))
                             if source.get("type") == "doc" else resolution_evidence(source.get("comment", "")))
            quote, action = citation.get("source_excerpt", ""), step.get("text", "")
            if (len(quote) > 500 or not evidence_quote_is_present(quote, evidence)
                    or not step_is_supported(action, quote)
                    or not step_is_supported(action, evidence)):
                return ["A drafted action changes or omits source details, negation or conditions",
                        f"Cited source: {key}"]
            positions = [index for index, clause in enumerate(_clauses(evidence))
                         if any(_tokens(clause) == _tokens(part) for part in _clauses(action))]
            step_positions.setdefault(key, set()).update(positions)
        for key, positions in step_positions.items():
            if positions and min(positions) < last_position.get(key, -1):
                return ["Draft reorders the documented procedure", f"Cited source: {key}"]
            if positions:
                last_position[key] = max(positions)
                used_positions.setdefault(key, set()).update(positions)
    for key, positions in used_positions.items():
        if positions != set(range(max(positions) + 1)):
            return ["Draft omits a prerequisite action from the cited procedure", f"Cited source: {key}"]
    return []


def proposal_quality(rule: dict | None, candidates: list[dict], draft: dict | None,
                     min_score: float, source_tiers: dict[str, str],
                     query_step: str = "", query_error: str = "",
                     query_context: dict | None = None,
                     routing_policy: dict | None = None) -> tuple[str, list[str]]:
    """Check every cited source. No unrelated top candidate can authorize a step."""
    if rule:
        answer = (rule.get("workaround_text") or "").strip()
        steps = (draft or {}).get("steps") or []
        if (answer and not (draft or {}).get("decline") and len(steps) == 1
                and steps[0].get("source_key") == f"RULE:{rule.get('id', '')}"
                and steps[0].get("text", "").strip() == answer):
            return "high", ["Approved rule matched the failure; action preserved exactly"]
        return "medium", ["Draft does not preserve the approved rule action"]
    if not candidates:
        return "low", ["No historical candidates"]
    ranked = prioritize_candidates(candidates, min_score, source_tiers, query_step, query_error,
                                   query_context, routing_policy)
    if not draft or not draft.get("steps") or draft.get("decline"):
        tier, reasons = candidate_quality(ranked[0], min_score, source_tiers,
                                         query_step, query_error, query_context, routing_policy)
        return ("medium" if tier == "high" else tier), [*reasons, "No approved evidence-grounded fix steps"]
    if len(draft["steps"]) > 5:
        return "medium", ["Draft contains too many steps for automatic posting"]
    support_reasons = draft_support_reasons(candidates, draft)
    if support_reasons:
        return "medium", support_reasons
    allowed = {(c.get("key") or c.get("filename") or ""): c for c in candidates}
    for step in draft["steps"]:
        citations = [{"source_key": step.get("source_key", ""),
                      "source_excerpt": step.get("source_excerpt", "")},
                     *step.get("supporting_sources", [])]
        for citation in citations:
            key = citation.get("source_key", "")
            source = allowed.get(key)
            if source is None:
                return "medium", ["A drafted step cites a source outside the selected candidates"]
            tier, reasons = candidate_quality(source, min_score, source_tiers,
                                             query_step, query_error, query_context, routing_policy)
            if tier != "high":
                return tier, [*reasons, f"Cited source: {key}"]
    return "high", ["Every action has applicable historical evidence and a faithful supporting excerpt"]
