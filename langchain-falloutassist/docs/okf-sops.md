# OKF documents and SOPs

For a beginner introduction, see the [100-line summary](okf-quickstart.md) and
[100-line Python starter](examples/okf_starter.py), including local usage and optional API upload.

Fallout Assist reads and writes a bounded profile of Google's Open Knowledge Format
(OKF) v0.2 using the existing LangChain and LangGraph pipeline. OKF is the Markdown
and YAML representation of knowledge. This integration does not add Google ADK,
the Google reference agent, Gemini or BigQuery.

## Use it in the dashboard

For an existing Word (.docx), selectable-text PDF, TXT or ordinary Markdown SOP,
choose **SOP** and upload it directly. The app deterministically converts its
content to OKF Markdown, retains the original, updates the knowledge contents and
change log, then indexes usable passages. No model generates or rewrites actions
during conversion. Select **View** to download Markdown and inspect conversion notes.

Fill in **OKF metadata** before upload: choose a knowledge type and lifecycle
status, enter a version, tags, short description and optional original-source URL.
Enter the failed step, error, order context and release in the applicability form.
The **Selected YAML metadata preview** shows these values without requiring you
to write YAML. A source URL is provenance only; it does not fetch a Confluence page.
The app also retains the uploaded original and assigns its bundle reference.
Blank metadata controls preserve values already present in an OKF file. Explicitly
selected type/status/version/tags/description replace those fields; an entered
source URL is appended to the sources. Existing failure-context conflicts are
still rejected. Choose **Draft** if the procedure should remain reference-only.

Newly converted SOPs use `type: Playbook`, `status: stable` and `version: "1"` to
preserve the existing upload-to-search behavior. Stable means eligible for the
existing evidence checks; it is not verification or approval. No `verified` event
is invented. Uploaded OKF documents retain their declared lifecycle: draft,
deprecated and expired procedures are still excluded from suggestion retrieval.
Reference-document uploads keep their existing behavior and do not create procedures.

If you prefer to author structured Markdown directly:

1. Open **SOP upload** and download the draft SOP template.
2. Fill in the source, failure signature, applicable release and actual procedure.
   Remove optional applicability fields that genuinely do not restrict the procedure.
3. Keep `status: draft` until the document is ready for retrieval. After checking its
   evidence and applicability, set `status: stable` in the file and upload it.
4. Leave matching upload-form applicability fields blank. File metadata fills them;
   conflicting non-empty form values are rejected instead of silently overriding the file.
5. Select **View** to inspect context, metadata and retrieval eligibility. Use
   **Download original file** for the exact upload or **Export OKF Markdown** for
   reusable knowledge. Existing PDF, DOCX, TXT and ordinary Markdown uploads still work.

Exporting an ordinary reference document wraps its extracted text and applicability
in draft OKF Markdown. It records the original file's application URL as its source.
It does not generate new fix steps or invent verification events. Scanned PDFs still
need a text layer; this feature does not add OCR. Exporting alone does not change the
library or make that exported draft searchable.

## Managed knowledge folder

SOP uploads write the following under `data/knowledge/` by default:

```text
knowledge/
  index.md                         # Links to the procedures and update log
  log.md                           # Dated upload, indexing and removal events
  procedures/
    index.md                       # Titles, lifecycle and indexing status
    no-subscriber-exists-<id>.md    # Converted SOP, YAML metadata and source text
  references/
    <id>.docx                      # Original bytes; extension matches the upload
```

The generated filename includes a unique document ID so matching titles cannot
overwrite each other. Original-source references use bundle-relative paths.
Word headings, common decimal/bullet lists and tables are retained as Markdown;
complex numbering and images generate conversion notes. PDF extraction preserves
readable text but may lose layout or table structure. Scanned PDFs require OCR
before upload; direct Confluence-page import is not added by this change.

`index.md` and `log.md` are navigation/history files, not retrieval evidence. Only
the SOP body is chunked and submitted to the existing semantic/lexical index.
The database remains authoritative. Files are managed output: edit and reupload
the source rather than editing generated files in place. Upload/retry/removal use
the existing ingestion lease and each filesystem write is replaced atomically.
Failed preparation retains original and converted text in the database; the
dashboard offers Retry indexing to recreate files and retry the search index.
Retries reuse the same path and do not create another upload event. Removal
deletes that procedure and its mirrored original and updates navigation and log.

Set `OKF_BUNDLE_DIR` to override the output directory. Mount it on persistent
storage when running in containers and back it up with the application database.
The default `data/` path is already excluded from Git. Each upload is a separate
document; no automatic SOP supersession or bundle ZIP import is introduced.
Older uploads are unchanged; reupload them to opt into automatic conversion.

## Supported Markdown profile

See [the template](examples/okf-sop-template.md). A `.md` file beginning with YAML
frontmatter containing `type` is handled as OKF. A file without `type` uses the
ordinary conversion path when uploaded as an SOP. Only `type` is universally required by the OKF format;
the application additionally requires a usable body of at least 20 characters.

| Field | Application behavior |
| --- | --- |
| `type`, `title` | Concept type and optional default display title; an explicit upload title takes precedence |
| `status` | `draft` and `deprecated` are reference-only; omitted status defaults to `stable`, as in OKF |
| `stale_after` | ISO datetime with timezone; expiry is checked during indexing, search, evidence assessment and immediately before posting |
| `sources` | Preserved provenance entries; each entry requires `resource`; optional source IDs must be unique |
| `generated`, `verified` | Preserved declarations, with validated actor/timestamp shapes; never human approval or a relevance-score boost |
| `tags`, unknown extension fields | Retained as metadata, without inventing operational semantics |
| `version` | Fallout Assist extension identifying the document revision; retained in source details |
| `failed_step` or `step` | Failure context used for search and applicability |
| `error_description` or `error` | Error text used for search and applicability |
| `error_code` | Combined with the message when needed; conflicting explicit codes are rejected |
| `order_type`, `order_reason` | Optional applicability restrictions |
| `applicable_release` or `release` | A single exact applicable release; a missing or conflicting current release excludes that OKF source from local retrieval |

These are application-profile limits, not additional requirements of the universal
OKF specification: frontmatter is limited to 16,384 characters, 2,000 YAML events and ten levels
of nesting. Aliases, duplicate keys and unsafe YAML tags are rejected. Provenance
lists, tags and verification events have bounded sizes. Existing 10 MB upload and
200,000-character extracted-text limits apply. `index.md` and `log.md` are reserved
OKF navigation names and cannot be uploaded as typed procedure concepts.

This integration converts individual SOPs and maintains a bundle. It does not import
ZIP bundles, crawl references, download the resources in `sources`, execute attached
code or attest computations. Relative provenance resources remain recorded references;
upload the original supporting document separately when readers need it in the library.

## Retrieval and evidence

The YAML header is kept in document context and source metadata; it is removed from
embedding and prompt body text. The original bytes remain downloadable. The Markdown
body uses the existing bounded document chunks, semantic embeddings, lexical search,
reranker and evidence gates. Long documents retain the existing review requirement
for passages belonging to a larger procedure.

The `Workaround`, `Procedure`, `Steps`, `Resolution` or `Fix` Markdown section supplies
the action evidence. `Preconditions` or `Prerequisites` are retained in the citation
gate, so a draft cannot silently omit a required preceding check. Source IDs, URLs,
declared provenance and document versions are exposed through `source_details` in
investigation results and downstream knowledge packages.

Stable status only enables consideration by the existing evidence rules. It does
not mean the workaround is verified for the incoming ticket. Declared verification
events cannot bypass failure matching, source quality, reranking or action fidelity.
Expiry is checked at request time even if an old index record still has a high tier.
Draft, deprecated and expired files remain inspectable and downloadable.

Versions are metadata in this release. Uploading another revision creates another
document; it does not automatically supersede an existing stable upload. After
checking a replacement, remove the older active copy from the library. Keep your
Markdown history in Git if you need the full revision archive. No document-writing
agent is added to the ticket inflow path.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/documents/okf-template` | Download a draft SOP template as Markdown |
| POST | `/api/documents` | Existing multipart upload; accepts OKF `.md` files |
| GET | `/api/documents/knowledge-files/index` | Download the managed root contents page |
| GET | `/api/documents/knowledge-files/procedures` | Download the managed procedures listing |
| GET | `/api/documents/knowledge-files/log` | Download the managed change log |
| GET | `/api/documents` | Existing list, with `knowledge_format` and OKF lifecycle/eligibility summaries |
| GET | `/api/documents/{id}` | Existing detail, including full metadata in `context.okf` |
| GET | `/api/documents/{id}/file` | Download exact original bytes |
| GET | `/api/documents/{id}/okf` | Export Markdown with OKF frontmatter |
| POST | `/api/documents/{id}/index` | Retry indexing or reevaluate lifecycle eligibility |

Multipart uploads accept optional `metadata_json` for SOPs. For example:

```json
{"type":"Playbook","status":"draft","version":"2","tags":["aria","subscriber"],"source_url":"https://wiki.example/sop"}
```

Other supported metadata form keys are `description` and `stale_after` (a timezone-
qualified ISO timestamp). The existing `step`, `error`, `order_type`, `order_reason`
and `release` multipart fields remain separate. The server rejects invalid metadata
before persistence and does not accept a `verified` declaration from this form.

Existing browser CSRF and service-key rules apply. Metadata validation returns HTTP
400 without saving an invalid upload. Downloads have Markdown content types and
attachment filenames; no new authentication or external credentials are introduced.
The existing JSON database columns store the added metadata, so no schema migration
or Jira reingestion is required. Previously uploaded Markdown is not automatically
reinterpreted: export/reupload it to opt into the new metadata behavior.

## Checks

`tests/test_okf.py` covers parsing and round trips, unsafe/oversized YAML, lifecycle,
expiry after indexing, release restrictions, prerequisite preservation, provenance,
posting guards, original-file retention, the template route and export. External
services and embedding calls are mocked; database checks use isolated SQLite files.
`tests/test_sop_bundle.py` covers Word/PDF conversion, navigation/logging, unique
paths, lifecycle preservation, upload/download APIs, deletion and disk/index recovery.

Official sources: [OKF specification](https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md)
and [project overview](https://github.com/GoogleCloudPlatform/open-knowledge-format).
