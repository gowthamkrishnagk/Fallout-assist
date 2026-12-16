"""Run ingestion and Jira scans once or on independent intervals."""

from __future__ import annotations

import argparse
import signal
import time

from falloutassist_next import storage
from falloutassist_next.service import ingest_once, scan_once


def _graceful_exit(signum, _frame) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--analytics-loop", action="store_true", help="Dedicated daily reporting worker; never runs ticket scans")
    args = parser.parse_args()
    if not args.once and not args.loop and not args.analytics_loop:
        parser.error("Choose --once, --loop or --analytics-loop")
    storage.initialize()
    # systemd stops the worker with SIGTERM. Raising SystemExit lets each job's
    # finally block release the lease it owns instead of leaving it to expire.
    signal.signal(signal.SIGTERM, _graceful_exit)
    if args.analytics_loop:
        from falloutassist_next.fallout_analytics import scheduled_tick
        while True:
            print(scheduled_tick(), flush=True)
            if args.once:
                return
            time.sleep(5)
    from falloutassist_next import progressive_reviews
    progressive_reviews.dispatch()
    next_ingest = next_scan = 0.0
    next_writer = time.monotonic()
    previous_intervals = None
    while True:
        progressive_reviews.dispatch()
        settings = storage.settings()
        now = time.monotonic()
        intervals = (settings["ingest_interval_minutes"], settings["scan_interval_seconds"])
        if previous_intervals is None:
            # The full history was ingested during deployment. Start the first
            # inflow scan immediately, then wait the configured interval before
            # running another history sync.
            next_ingest = now + intervals[0] * 60 if intervals[0] else float("inf")
            next_scan = now if intervals[1] else float("inf")
        else:
            if intervals[0] != previous_intervals[0]:
                next_ingest = now + intervals[0] * 60 if intervals[0] else float("inf")
            if intervals[1] != previous_intervals[1]:
                next_scan = now + intervals[1] if intervals[1] else float("inf")
        previous_intervals = intervals
        if settings["ingest_interval_minutes"] and now >= next_ingest:
            try:
                print(ingest_once(), flush=True)
            except Exception as exc:
                print(f"Ingestion failed: {type(exc).__name__}: {exc}", flush=True)
            next_ingest = time.monotonic() + settings["ingest_interval_minutes"] * 60
        if settings["scan_interval_seconds"] and now >= next_scan:
            try:
                print(scan_once(), flush=True)
            except Exception as exc:
                print(f"Scan failed: {type(exc).__name__}: {exc}", flush=True)
            next_scan = time.monotonic() + settings["scan_interval_seconds"]
        writer_minutes = settings.get("knowledge_writer_interval_minutes", 0)
        if (settings.get("knowledge_writer_mode", "off") != "off" and writer_minutes
                and time.monotonic() >= next_writer):
            # Jira -> 8010-shape ticket index -> Synapt outbox; see knowledge_writer.py.
            from falloutassist_next import knowledge_writer
            try:
                report = knowledge_writer.run_once()
                print({name: report.get(name) for name in ("mode", "queued", "queued_versions", "sent",
                                                            "indexed", "send_errors")}, flush=True)
            except Exception as exc:
                print(f"Knowledge writer failed: {type(exc).__name__}: {exc}", flush=True)
            next_writer = time.monotonic() + writer_minutes * 60
        if args.once:
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
