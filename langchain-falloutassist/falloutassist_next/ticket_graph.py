"""One-hop ticket relationships; weak pointer nodes never become action evidence."""

import json
import re
from threading import Lock

from .fallout_context import normalize_signature

_lock = Lock()
_cached = None
_pointer = re.compile(r"(?i)\b(?:refer(?:red)?\s+to|see|duplicate\s+of|duplicated\s+ticket)\b")
_reference = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.I)


def _snapshot():
    from . import storage
    global _cached
    with _lock, storage.connect() as db:
        stamp = db.execute("SELECT count(*) AS n,max(indexed_at) AS updated FROM source_docs").fetchone()
        generation = (stamp["n"], stamp["updated"])
        quality = db.execute("SELECT max(updated_at) AS updated FROM source_quality").fetchone()["updated"]
        token = (generation, quality, storage.get_state("corpus_version"))
        if _cached and _cached[0] == token:
            return _cached[1]
        signatures, buckets, links, eligible, nodes = {}, {}, {}, set(), set()
        rows = db.execute("SELECT d.source_key,d.step,d.error,d.body,d.metadata_json,q.tier "
                          "FROM source_docs d LEFT JOIN source_quality q ON "
                          "q.source_key=d.source_key AND q.source_type=d.source_type WHERE d.source_type='ticket' "
                          "ORDER BY d.issue_updated DESC,d.source_key")
        for row in rows:
            metadata = json.loads(row["metadata_json"] or "{}")
            status = str((metadata.get("ticket_context") or {}).get("ticket_identity", {}).get("status", "")).casefold()
            if "cancel" in status:
                continue
            key = row["source_key"]
            nodes.add(key)
            if row["tier"] in {"high", "medium"}:
                eligible.add(key)
            if row["step"].strip() and row["error"].strip():
                signature = (normalize_signature(row["step"]), normalize_signature(row["error"]))
                signatures[key] = signature
                buckets.setdefault(signature, []).append(key)
            if _pointer.search(row["body"]):
                for reference in _reference.findall(row["body"]):
                    reference = reference.upper()
                    if reference != key:
                        links.setdefault(key, set()).add(reference)
                        links.setdefault(reference, set()).add(key)
        graph = (signatures, buckets, links, eligible, nodes)
        _cached = (token, graph)
        return graph


def expand(seeds, excluded, cap=8):
    signatures, buckets, links, eligible, nodes = _snapshot()
    seeds = list(dict.fromkeys(seeds))[:6]
    found = {}
    for seed in seeds:
        if seed not in nodes:
            continue
        signature = signatures.get(seed)
        siblings = buckets.get(signature, [])
        related = [(key, "ticket_reference") for key in sorted(links.get(seed, []))]
        if len(siblings) <= 200:
            related += [(key, "failure_signature") for key in siblings]
        for key, relation in related:
            if key in excluded or key in seeds or key in found or key not in eligible:
                continue
            found[key] = {"key": key, "seed": seed, "relation": relation}
            if len(found) >= cap:
                return list(found.values())
    return list(found.values())
