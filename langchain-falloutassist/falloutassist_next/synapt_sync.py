"""Scheduled export of NEWLY resolved tickets to Synapt.

Reads ticket records straight from the 8010 index's Chroma SQLite file, read-only
(no Chroma client, no writes, one short query), keeps tickets updated since the
cut-off that have never been sent, and pushes them through synapt_export.

"New" is deliberately narrow:
  * updated at or after the cut-off (fixed at the first run, stored in state), so
    the ~15k historical tickets are never pushed by accident — a backfill is a
    separate, explicit decision (--since);
  * never sent before (not in the manifest). A ticket already in Synapt whose fix
    was edited is counted, not re-sent: Synapt cannot update or delete documents
    yet, so re-sending would leave two versions side by side.

  python -m falloutassist_next.synapt_sync --index ~/falloutAssist/trackers/workaround_index/chroma.sqlite3 \
      --state data/synapt_sync            # dry run: writes documents, sends nothing
  ... --push                              # sends new tickets
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import synapt_export

TICKET_COLLECTIONS = ("workarounds_step", "workarounds_error")


def read_records(index_db: Path, since_ts: float, timeout: float = 5.0) -> list[dict]:
    """Ticket chunk metadata updated at/after since_ts, from the Chroma SQLite file.

    Opened with mode=ro: the 8010 app keeps writing; this process only reads, and
    the single query is bounded by the updated_ts filter so it holds its shared
    lock for well under a second."""
    uri = f"file:{index_db.as_posix()}?mode=ro"
    db = sqlite3.connect(uri, uri=True, timeout=timeout)
    try:
        segments = [row[0] for row in db.execute(
            "SELECT s.id FROM segments s JOIN collections c ON c.id = s.collection "
            "WHERE s.scope = 'METADATA' AND c.name IN (?, ?)", TICKET_COLLECTIONS)]
        if not segments:
            raise RuntimeError(f"No ticket collections found in {index_db}")
        marks = ",".join("?" * len(segments))
        rows = db.execute(
            f"SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value "
            f"FROM embeddings e JOIN embedding_metadata m ON m.id = e.id "
            f"WHERE e.segment_id IN ({marks}) AND e.id IN ("
            f"  SELECT id FROM embedding_metadata WHERE key = 'updated_ts' AND float_value >= ?)",
            (*segments, since_ts)).fetchall()
    finally:
        db.close()
    chunks: dict[str, dict] = {}
    for chunk_id, key, s, i, f, b in rows:
        if key.startswith("chroma:"):
            continue
        value = s if s is not None else i if i is not None else f if f is not None else b
        chunks.setdefault(chunk_id, {})[key] = value
    return [meta for meta in chunks.values() if meta.get("source", "ticket") == "ticket"]


def _load_state(state_dir: Path) -> dict:
    path = state_dir / "sync_state.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def _save_state(state_dir: Path, state: dict) -> None:
    (state_dir / "sync_state.json").write_text(json.dumps(state, indent=1), "utf-8")


def run(index_db: Path, state_dir: Path, push: bool = False, since: str | None = None,
        now: float | None = None) -> dict:
    state_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(state_dir)
    now = time.time() if now is None else now
    if since:
        cutoff = datetime.fromisoformat(since)
        if cutoff.tzinfo is None:
            cutoff = cutoff.replace(tzinfo=timezone.utc)
        state["since"] = cutoff.timestamp()
    state.setdefault("since", now)            # first run fixes the cut-off at "now"
    records = read_records(index_db, state["since"])
    report = synapt_export.export(records, state_dir, push=push, new_only=True)
    report.update(mode="push" if push else "dry_run",
                  since=datetime.fromtimestamp(state["since"], timezone.utc).isoformat(),
                  records_read=len(records),
                  ran_at=datetime.fromtimestamp(now, timezone.utc).isoformat())
    state["last_run"] = report
    _save_state(state_dir, state)
    return report


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", required=True, type=Path, help="8010 chroma.sqlite3")
    parser.add_argument("--state", required=True, type=Path, help="state/manifest folder")
    parser.add_argument("--push", action="store_true", help="send to Synapt (default: dry run)")
    parser.add_argument("--since", help="ISO time; overrides the stored cut-off (backfill)")
    args = parser.parse_args(argv)
    report = run(args.index.expanduser(), args.state.expanduser(), push=args.push, since=args.since)
    print(json.dumps(report, indent=1))
    return 1 if report.get("errors") else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
