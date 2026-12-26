# Scoped project memory update

This update extends the existing local-first memory index with optional,
explicitly scoped recall. It is a source update, not an automatic migration or
public package release.

## Changes

- Opt-in Pi JSONL, Codex rollout JSONL and FreeHand session transcripts:
  validate canonical project ownership, retain typed user/assistant text with
  source locators, and reconcile changed or withdrawn sources. Explicit source
  events use targeted refresh; full sync remains the recovery path.
- Persistent generic-file exclusions preserve the source boundary after an
  opted-in transcript is withdrawn. Reject multiply-linked files under this
  policy. Typed embeddings require a trusted numeric-loopback endpoint;
  unsafe configurations fail explicitly and retain lexical retrieval.
- A separate owner-scoped, read-only stdio MCP entrypoint exposes three tools:
  bounded lexical memory search, exact source-chunk reads, and decision recall.
  There is no automatic cross-project fallback.
- Optional trusted evidence-linked decision writes require an indexed source
  fingerprint and expected prior decision version. Changed or unavailable
  evidence is marked during recall.
- Local-only operator artifacts, database files, derived indexes and named
  evaluation receipts are excluded by Git rules. Review staged source
  independently; ignored paths do not make a repository safe to publish.

## Use and limitations

Use Chittam when earlier work, decisions, rationale or source evidence matter.
Skip it for simple current-code reads and when project scope or permission is
unclear. Verify consequential results against current sources. The scoped
tool interface is not multi-tenant authentication or a filesystem sandbox.
Pattern-based redaction and link checks do not guarantee complete secret
detection. Existing backups, derived artifacts and physical retention require
separate review. No automatic migration, global registration or background
watcher activation occurs with this update.

Tests cover synthetic format parsing, exact source locators, changed/deleted
source reconciliation, project-filter negatives, local endpoint guards,
scoped stdio retrieval and evidence-linked decision behavior. The reviewed
candidate passed 85 tests with one skip. These bounded tests do not establish
universal compatibility, general semantic accuracy, or competitive superiority.

See [explicit transcripts](LOCAL_TRANSCRIPTS.md), [scoped MCP](SCOPED_MCP.md)
and [agent integration](AGENT_FIRST_INTEGRATION.md). Start with disposable
synthetic data and an explicit scope, then review any live migration separately.
