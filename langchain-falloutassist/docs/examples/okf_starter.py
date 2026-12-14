r"""OKF starter: run from the langchain-falloutassist directory.
Create a draft (the output must not already exist):
  .\.venv\Scripts\python.exe docs/examples/okf_starter.py --output sample-okf.md
Validate an existing Markdown file without modifying it:
  .\.venv\Scripts\python.exe docs/examples/okf_starter.py --file sample-okf.md
Optional upload to your running app (drafts remain reference-only):
  $env:FALLOUTASSIST_API_KEY = "<your saved FalloutAssist API key>"
  .\.venv\Scripts\python.exe docs/examples/okf_starter.py --file sample-okf.md --upload http://127.0.0.1:8012
For private HTTPS certificates, set FALLOUTASSIST_CA_BUNDLE to your CA file.
Use real source-supported actions before reviewing and marking a file stable.
This example needs the app environment (PyYAML; requests for upload only).
No Google ADK, model call, Jira write or network access is needed by default.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from falloutassist_next import okf

METADATA = {
    "type": "Playbook",
    "title": "Demonstration SOP - replace before operational use",
    "status": "draft",
    "version": "1",
    "tags": ["example", "sop"],
    "sources": [{"id": "sop-source", "resource": "https://example.invalid/sop"}],
    "failed_step": "Example failed operation",
    "error_description": "EXAMPLE-001: demonstration failure",
}
BODY = """# When to use
Demonstration only; replace this scope with the actual failure conditions.

# Preconditions
Confirm the real source procedure and applicable environment before proceeding.

# Workaround
1. Replace this placeholder with a source-supported action.[^sop-source]
2. Preserve the approved action order and all required checks.

# Verify the result
Replace this text with the source-supported success criteria.

# When to stop
Stop and request review when the source or applicability is uncertain.

[^sop-source]: Placeholder reference; replace with the actual source.
"""


def upload(base_url: str, path: Path) -> None:
    import requests
    parts = urlsplit(base_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc or parts.username:
        raise ValueError("Upload URL must be an HTTP(S) app URL without credentials.")
    if parts.query or parts.fragment:
        raise ValueError("Upload URL must not contain a query or fragment.")
    key = os.environ.get("FALLOUTASSIST_API_KEY", "").strip()
    if not key:
        raise ValueError("Set FALLOUTASSIST_API_KEY before requesting upload.")
    # TLS verification stays enabled; optionally trust your organization's CA.
    verify = os.environ.get("FALLOUTASSIST_CA_BUNDLE") or True
    with path.open("rb") as source:
        response = requests.post(
            base_url.rstrip("/") + "/api/documents",
            headers={"Authorization": "Bearer " + key},
            files={"file": (path.name, source, "text/markdown")},
            data={"kind": "sop"}, timeout=(5, 30), verify=verify,
        )
    response.raise_for_status()
    result = response.json()
    print({name: result.get(name) for name in ("id", "status", "searchable_chunks")})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--file", type=Path, help="Validate an existing OKF Markdown file")
    mode.add_argument("--output", type=Path, default=Path("sample-okf.md"))
    parser.add_argument("--upload", metavar="APP_URL", help="Explicitly upload after validation")
    args = parser.parse_args()
    path = args.file if args.file is not None else args.output
    if args.file is None:
        with path.open("x", encoding="utf-8", newline="\n") as target:
            target.write(okf.render(METADATA, BODY))
    body, metadata = okf.parse(path.name, path.read_text(encoding="utf-8-sig"))
    if metadata is None:
        raise ValueError("Expected a .md file with OKF YAML frontmatter and type.")
    print({"file": str(path), "title": metadata.get("title"), "body_characters": len(body)})
    print({"status": metadata.get("status", "stable"), "version": metadata.get("version")})
    print({"reference_only_reasons": okf.ineligibility(metadata)})
    if args.upload:
        upload(args.upload, path)

if __name__ == "__main__":
    main()
