# FalloutAssist

FalloutAssist reads Jira fallout tickets, finds relevant historical resolutions,
and generates evidence-backed workaround suggestions. It also exposes separate
FalloutAssist and Atlassian Rovo proposals as knowledge for a future action agent.

The active implementation is in **`langchain-falloutassist/`**. Start here:

| Document | Purpose |
| --- | --- |
| [Application README](langchain-falloutassist/README.md) | Architecture, retrieval, storage, models, caches, authentication, APIs and source map |
| [Operations and coding-assistant SOP](langchain-falloutassist/SOP.md) | Startup, configuration, daily operations, troubleshooting, deployment, recovery and safe code changes |

## Run the existing local app

The current local development target is **127.0.0.1:8012**. From this repository
root, with the project environment already configured:

```powershell
Set-Location .\langchain-falloutassist
& .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8012 --workers 1 --access-log
```

Open <http://127.0.0.1:8012>. Use the virtual environment inside
`langchain-falloutassist/`; the repository-root `.venv` is a different environment
and may lack the active app's dependencies. Fresh setup and the separate scheduler
worker are covered in the [SOP](langchain-falloutassist/SOP.md).

## Read before changing the system

- Root `app.py` forwards to the active LangChain app. The earlier implementation
  remains in `legacy_app.py` and other root modules. Historical references to
  "old 8010" describe a deployment; a port alone does not identify its code.
- Synchronous FalloutAssist previews and knowledge jobs do not post
  Jira comments. Scans can post when their publishing settings permit it.
- 8012 retains Rovo MCP search; the separate agent/A2A integration is removed.
- PostgreSQL or explicitly selected SQLite stores application state; Chroma stores
  the local vector index. Redis is optional for AI match-score caching. Encrypted downstream job state is stored in application-database records.
- This checkout contains work in progress. Read the current diff and the SOP's
  coding-assistant handoff before editing or deploying. Documentation describes
  implementation behavior, not a guarantee that a remote server runs this revision.
