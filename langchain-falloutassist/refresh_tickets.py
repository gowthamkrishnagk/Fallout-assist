"""Refresh named Jira tickets in the history index. Dry run unless --apply is given.

Examples:
  python refresh_tickets.py SAC-900001 SAC-900004            # report what would change
  python refresh_tickets.py --file keys.txt --apply          # write the allowlisted tickets

Only the listed tickets are written. Tickets Jira does not return are reported,
never deleted. --apply takes the jira_ingest lease and refuses to run beside an
ingestion. A dry run takes no lease, makes no schema change and opens the database
read-only; it still reads Jira (GET requests only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from falloutassist_next import storage
from falloutassist_next.service import refresh_tickets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--file", help="File with one issue key per line")
    parser.add_argument("--apply", action="store_true", help="Write changes (default is a dry run)")
    args = parser.parse_args()
    keys = list(args.keys)
    if args.file:
        keys += [line.strip() for line in Path(args.file).read_text().splitlines() if line.strip()]
    if args.apply:
        storage.initialize()  # Schema upgrades only when writing is intended.
    print(json.dumps(refresh_tickets(keys, dry_run=not args.apply, actor="refresh_tickets.py"), indent=2))


if __name__ == "__main__":
    main()
