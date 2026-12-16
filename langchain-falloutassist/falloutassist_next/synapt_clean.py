"""Personal-data cleaning for documents bound for Synapt, before they reach the outbox.

Synapt cannot delete a document, so anything doubtful is held for a person instead of
being sent. This runs before ``synapt_export.render``, whose own ``scrub`` still masks
emails, Salesforce ids, IP addresses and runs of 6+ digits.

  * removed   formatted phone numbers, Jira user mentions, @names, UUIDs, and the names
              of known staff (anyone who was ever an assignee or fix author in the
              ticket index).
  * held      text that still looks like a person's name but cannot be decided by rule:
              an unknown name after a greeting or a title, a labelled customer name, or
              a single word that is some staff member's first or last name.

A customer name in plain prose, with none of those signs, cannot be recognised by rules.

Raise CLEAN_VERSION when a rule changes: waiting documents are then cleaned again, and
none cleaned by older rules is sent.
"""

from __future__ import annotations

import re
from collections import Counter

CLEAN_VERSION = 1
FREE_TEXT = ("comment_body", "wa_cause", "wa_solution", "wa_system", "wa_customer", "wa_category")
SIGNATURE = ("step", "error", "order_type", "order_reason")   # matched by the verifier: names and ids stay

_PHONE = re.compile(r"(?<![\w.-])(?:\+?\d{1,2}[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A stored comment is cut at 1000 characters, so the closing bracket can be missing.
_MENTION = re.compile(r"\[~[^\]\s]*\]?")
_AT_NAME = re.compile(r"(?<![\w.])@[^\W\d_][\w.-]*")
_UUID = re.compile(r"\b[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}\b", re.I)

_CAP = r"[A-ZÀ-Þ][a-zß-ÿ]+"
_GREETING = re.compile(rf"\b(?:hi|hello|hey|dear|thanks|thank you|regards|cc)\b[ \t]*[,:]?[ \t]+({_CAP})", re.I)
_TITLE = re.compile(rf"\b(?:Mr|Mrs|Ms|Miss|Sr|Sra|Srta)\.?[ \t]+({_CAP})")
# "@Maria Lopez": the second name is still there after the first was removed.
_LEFTOVER = re.compile(rf"<PERSON>[ \t]+({_CAP})")
_LABELLED = re.compile(r"\b(?:customer|client|subscriber|caller|account holder)(?:'s)?[ \t]+name\b[ \t]*(?:is|[:=|])[ \t]*(?!<|n/?a\b)([^\s|].*)",
                       re.I)
# Words that follow a greeting, or are also names, in ordinary fix text.
_ORDINARY = frozenset("""
    all and as at both check done everyone folks for guys in it kindly mark may nokia no now order please
    need regards reporter retry sac sales salesforce step support team thanks the there this to we will with you your
    activate add cancel change close complete confirm create delete fix grant open remove update verify
    """.split())
_NOT_A_PERSON = re.compile(r"\b(?:bot|automation|team|support|service|admin|system|jira)\b", re.I)


class People:
    """Known staff names: full names are removed, single name parts are only recognised."""

    def __init__(self, names) -> None:
        self.names = sorted({" ".join(str(n).split()) for n in names if n and not _NOT_A_PERSON.search(str(n))},
                            key=len, reverse=True)
        full = [n for n in self.names if " " in n]
        self._full = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, full)) + r")(?!\w)", re.I) if full else None
        self.parts = {p for n in self.names for p in self.name_parts(n)}

    @staticmethod
    def name_parts(name: str) -> list[str]:
        return [p for p in re.split(r"[\s.]+", name or "")
                if len(p) > 2 and p[:1].isupper() and p.casefold() not in _ORDINARY]


def _remove(pattern, placeholder: str, text: str, found: Counter, label: str) -> str:
    text, count = pattern.subn(placeholder, text)
    if count:
        found[label] += count
    return text


def clean(meta: dict, people: People) -> tuple[dict, dict[str, int]]:
    """(record with personal data removed, how many of each kind were removed)."""
    out, found = dict(meta), Counter()
    own = {p for field in ("assignee", "comment_author") for p in People.name_parts(meta.get(field) or "")
           if not _NOT_A_PERSON.search(str(meta.get(field)))}
    own_parts = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(own, key=len, reverse=True)))
                           + r")(?!\w)") if own else None
    for field in (*FREE_TEXT, *SIGNATURE):
        text = out.get(field)
        if not isinstance(text, str) or not text:
            continue
        text = _remove(_MENTION, "<PERSON>", text, found, "user mentions")
        text = _remove(_EMAIL, "<EMAIL>", text, found, "emails")
        text = _remove(_PHONE, "<PHONE>", text, found, "phone numbers")
        if field in FREE_TEXT:
            text = _remove(_UUID, "<ID>", text, found, "ids")
            text = _remove(_AT_NAME, "<PERSON>", text, found, "user mentions")
            if people._full:
                text = _remove(people._full, "<PERSON>", text, found, "names")
            if own_parts:                       # this ticket's own engineer, by first or last name
                text = _remove(own_parts, "<PERSON>", text, found, "names")
        out[field] = text
    return out, dict(found)


def clean_text(text: str, people: People) -> tuple[str, dict[str, int], list[str]]:
    """The same rules for plain text such as an SOP: (text, what was removed, doubts)."""
    out, found = clean({"comment_body": text}, people)
    return out["comment_body"], found, doubts(out, people)


def doubts(meta: dict, people: People) -> list[str]:
    """Why a cleaned record still needs a person to look at it. Reasons never quote the text."""
    text = "\n".join(str(meta.get(field) or "") for field in FREE_TEXT)
    reasons = []
    if any(m.group(1).casefold() not in _ORDINARY and m.group(1)[0].isupper() for m in _GREETING.finditer(text)):
        reasons.append("possible name after a greeting")
    if any(m.group(1).casefold() not in _ORDINARY for m in _LEFTOVER.finditer(text)):
        reasons.append("possible surname next to a removed name")
    if _TITLE.search(text):
        reasons.append("possible name after a title")
    if _LABELLED.search(text):
        reasons.append("a customer name field has a value")
    if people.parts & set(re.findall(r"(?<!\w)[^\W\d_]+(?!\w)", text)):
        reasons.append("a word that is also a staff member's name")
    return reasons
