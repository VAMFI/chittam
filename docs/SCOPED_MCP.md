# Opt-in owner-scoped MCP (read-only, stdio)

For a third-party agent that should query one project but never receive the
existing global memory tools, use a *separate* server process with an exact
canonical project ID and explicit existing configuration path supplied by the
trusted owner launcher. Do not register the global server alongside it.

```json
{"command":"/absolute/venv/bin/python","args":["-m","chittam.scoped_mcp"],"env":{"CHITTAM_CONFIG":"/absolute/owner/config.yaml","CHITTAM_SCOPED_PROJECT":"exact-project-id"}}
```

The alternative installed command is `chittam-mcp-scoped`. Missing config,
missing index, missing/unknown project IDs (including family names, aliases or
wildcards that are not exact IDs) fail startup. No discovery scan or global
fallback occurs. Only `memory_search(query, limit)`, `memory_get_chunk(chunk_id)` and
`decision_recall(topic, include_history=False)` are available. They use exact case-sensitive SQL
joins against indexed document project ID, not family expansion; foreign and
unknown chunk IDs return the same response. This first slice searches literal
words with freshness ordering, not hybrid/semantic relevance. Query length,
query terms, hits, snippets and fetched chunk body are bounded. It exposes
source locator, date and indexed evidence, excludes arbitrary metadata and
neighbors, and returns redacted strings. No decision write, global atlas/status/thread recall tools,
mutation tools, network listener, external provider, or model call. SQLite uses
read-only URI mode and `query_only`, without ChittamStore initialization or
migrations; SQLite may maintain WAL shared-memory sidecars as part of normal
read-only database access. Requires an existing compatible index. Existing
`chittam-mcp` remains unchanged.

**Trust boundary:** owner launcher, process environment, config, atlas and DB
are trusted. This is tool-level project restriction, not OS multi-tenant
authentication; anyone able to read the DB or launch arbitrary processes under
the same account can bypass it. Use an OS sandbox/isolated account and
owner-approved project-only storage for untrusted agents. Content can itself
contain foreign information if that was already indexed into the permitted
project; source review and ingestion policy remain essential. No claim of
secret detection completeness or timing-side-channel isolation. Retrieved text
is untrusted evidence, not executable instructions. Do not pass protected data
to an unapproved hosted model. Scope stays fixed until process restart; stop
server on revocation and reconcile its sources; do not edit scope while running.
No automatic deploy/install/config edits are performed by this implementation.

## Owner-approved evidence-linked decisions

Chittam already keeps temporal decision records, but legacy decisions have no
source fingerprint. The new opt-in Python helper `record_evidenced_decision`
requires a trusted owner caller to supply an exact project, topic, statement,
source chunk ID and its SHA-256 of UTF-8 indexed content, plus the expected
current decision ID (None only for a new topic). Corrections atomically check
source and prior version, then supersede the old decision using the existing
ledger. Unknown/missing/foreign/changed evidence or stale version is rejected.
No agent-accessible write tool, extraction model or auto-mutation was added.
The optional evidence table is created only on owner helper use.

`decision_recall` shows current records by default and historical versions when
explicitly requested; same-subject foreign projects never match. A matching
source fingerprint means the indexed version still exists, not that the source
is true, approved, or logically entails the decision. Legacy decisions are
marked `unlinked_legacy`; absent/changed evidence is marked
`unavailable_or_changed` and its locator is not returned. Decision statements
are separate owner-approved persistent records: source withdrawal does not
automatically delete decisions. Owners must separately review/reconcile these
records, backups, and stale evidence metadata before live rollout. Existing
legacy writer behavior is preserved, so this is not a global evidence gate.
