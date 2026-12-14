1. OKF means Open Knowledge Format; this guide describes Fallout Assist's local implementation.
2. OKF represents knowledge as Markdown content plus YAML metadata.
3. Google publishes the specification, but the format is vendor-neutral.
4. OKF is a document format, not an agent orchestration framework.
5. LangChain remains the application's agent and model integration layer.
6. LangGraph remains the controller for retrieval, fallback and suggestion workflows.
7. This integration does not install Google ADK or Google's reference agent.
8. Gemini, BigQuery and Google Cloud credentials are not required for this integration.
9. Existing Jira history ingestion remains a separate source of evidence.
10. OKF is used here for SOPs and reference documents alongside Jira history.
11. An OKF concept is a UTF-8 Markdown file with YAML frontmatter.
12. Frontmatter begins and ends with a line containing three hyphens.
13. Everything after the closing delimiter is the Markdown body.
14. A bundle is a directory containing related concept files.
15. A practical layout is knowledge/procedures/ plus knowledge/references/.
16. A procedure file could be knowledge/procedures/aria-addon-14047.md.
17. Original source material could live under knowledge/references/.
18. The optional index.md file provides a navigable directory listing.
19. The optional log.md file records update history.
20. SOP uploads maintain a knowledge bundle; complete ZIP bundle imports are not supported.
21. Typed index.md and log.md concepts are rejected as procedure evidence.
22. Relative source paths are recorded but are not automatically downloaded or resolved.
23. Store Markdown in Git when you need reviewable history and differences.
24. type is the only universally required OKF metadata field.
25. Playbook is a suitable type for a procedure; Reference suits background knowledge.
26. Unknown type names are allowed when they are non-empty strings.
27. title supplies the default display title when the upload title is blank.
28. description can summarize the knowledge represented by the file.
29. tags provide optional labels and are preserved as metadata.
30. sources records the material from which a procedure was derived.
31. Every sources entry requires a non-empty resource value.
32. A resource can identify a document URL or a recorded relative reference.
33. A sources entry may have an id for stable per-claim references.
34. Source IDs must be unique within the uploaded file.
35. generated records the declared producer and optional creation timestamp.
36. verified records declared verification actors and timestamps.
37. Verification declarations do not automatically approve a workaround.
38. status accepts draft, stable or deprecated.
39. An omitted status defaults to stable under the format's convention.
40. Use draft explicitly while preparing or reviewing new knowledge.
41. stale_after specifies a freshness deadline with an explicit timezone.
42. ISO timestamps such as 2027-01-01T00:00:00Z are accepted.
43. Unknown extension fields are retained without inventing behavior for them.
44. version identifies a document revision and is an application extension.
45. failed_step or step describes the failure operation.
46. error_description or error describes the observed failure message.
47. error_code can supply a separate numeric or textual code.
48. The adapter combines an error code with its message when necessary.
49. Conflicting error codes or duplicate applicability aliases are rejected.
50. order_type and order_reason can restrict procedure applicability.
51. applicable_release or release identifies one exact applicable release.
52. Missing current release information excludes a release-restricted OKF source.
53. Conflicting upload-form applicability fields cannot silently override the file.
54. Use When to use to describe scope and matching conditions.
55. Use Preconditions or Prerequisites for required checks before corrective actions.
56. Use Workaround, Procedure, Steps, Resolution or Fix for ordered actions.
57. Use Verify the result to describe the expected recovery checks.
58. Use When to stop to record escalation conditions and exclusions.
59. Keep instance-specific customer identifiers out of reusable procedure instructions.
60. Preserve technical values, negation, action order and source references.
61. Open SOP upload, choose the file and enter metadata using the form and YAML preview.
62. SOPs convert to OKF Markdown under data/knowledge/procedures with the original retained.
63. Root and procedure index.md listings plus log.md are maintained automatically.
64. Select draft or stable explicitly; blank controls preserve file values or the new-SOP defaults.
65. Parsing and validation happen before an invalid OKF upload is stored.
66. Duplicate YAML keys, aliases and unsafe YAML tags are rejected.
67. Frontmatter is bounded to 16,384 characters and ten nesting levels.
68. Existing file-size and extracted-text limits still apply.
69. The original uploaded bytes remain available through the file download route.
70. YAML metadata is stored in the relational database context and source metadata.
71. The YAML header is excluded from the text sent for embedding.
72. The Markdown body is split into the existing bounded document chunks.
73. Chroma stores body embeddings linked by source_key and embedding version.
74. PostgreSQL or explicit SQLite stores full evidence, applicability and metadata.
75. Existing semantic and lexical searches retrieve candidate evidence.
76. OKF sources with conflicting or missing required applicability are excluded locally.
77. Draft, deprecated and expired documents remain reference-only.
78. Expiry is checked again during retrieval and evidence assessment.
79. Existing reranking and action-evidence gates still decide suggestion quality.
80. The action-evidence gate checks that required preceding actions are retained.
81. The publication path rechecks document lifecycle before a Jira write.
82. Long procedures retain the existing requirement to review the complete document.
83. Result source_details can expose the document revision and declared provenance.
84. OKF adds no separate knowledge-writing agent to the incoming-ticket path.
85. GET /api/documents/okf-template downloads a draft Markdown template.
86. POST /api/documents uploads a file using multipart form data.
87. GET /api/documents lists uploaded files and OKF lifecycle summaries.
88. GET /api/documents/{id} returns document detail and context.okf metadata.
89. GET /api/documents/{id}/file downloads the exact original upload.
90. GET /api/documents/{id}/okf exports extracted text and context as OKF Markdown.
91. Reference-document exports start as draft; converted SOP exports retain their stored lifecycle.
92. Exporting a file alone does not add the export back into the search index.
93. Review and upload the exported Markdown to opt into its metadata.
94. New uploads do not automatically supersede older stable document versions.
95. After checking a replacement, remove the older active copy from the library.
96. The starter script uses the actual parser and makes no upload unless requested.
97. Run it from the application directory with the existing virtual environment.
98. Official specification: https://github.com/GoogleCloudPlatform/open-knowledge-format/blob/main/SPEC.md
99. Application guide: [OKF SOPs](okf-sops.md); template: [draft SOP](examples/okf-sop-template.md).
100. Starter usage and code: [okf_starter.py](examples/okf_starter.py); this summary contains 100 physical lines.
