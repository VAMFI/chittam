# Opt-in local transcripts

Full collection accepts an explicit list of local files. The default is empty.
Each entry binds one file to an existing canonical atlas project ID. Use absolute
paths without symlinks. For example, the following is illustrative configuration.

```yaml
# Independent generic-file boundary; retain this after removing typed mappings.
generic_scan_exclude_paths:
  - /absolute/path/to/session.jsonl
  - /absolute/path/to/session
  - /absolute/path/to/rollout.jsonl

local_transcripts:
  - harness: pi
    path: /absolute/path/to/session.jsonl
    project_id: canonical-project-id
  - harness: freehand
    path: /absolute/path/to/session/transcript.json
    project_id: canonical-project-id
  - harness: codex
    path: /absolute/path/to/rollout.jsonl
    project_id: canonical-project-id
```

FreeHand requires a sibling session.json. No journals or backups are discovered.
Pi and Codex require their session header on the first line. Ownership comes
from the header or session cwd and must match the deepest canonical repository
and the configured project ID. Missing or mismatched ownership is rejected.
The privacy exclusions and transcript media setting apply. Only user and
assistant text blocks are retained, with known secret patterns redacted.
FreeHand and Codex typed blocks are explicitly filtered. Each document points
to its original one-based line or item ordinal.

Full sync is the supported initial and policy reconciliation entrypoint.
The watcher then adds the existing parent directories of explicitly opted-in
files (not a discovery scan for additional sessions). It accepts exact
transcript and FreeHand ownership sidecar events, uses the existing debounced
event batching, and reconciles only the affected typed source(s), including
deletions or ownership changes. Unrelated sibling files under the added
watch roots are ignored. Ordinary pre-existing watch roots retain their
usual scope; generic exclusions remain enforced there. For broad root/home
parents, use a dedicated source directory instead: those parent watches are
not registered solely because a file was selected. Restart the watcher and
run a full sync after config changes, or if an entire watched directory is
removed/recreated or not present at startup. OS event loss and in-progress
partial writes are not a durability guarantee; retain full reconciliation
as the recovery path.

Generic file collection reserves the explicitly configured paths and their
FreeHand session directory while configured. For overlapping scan roots,
the typed adapter now fails closed unless an independent
`generic_scan_exclude_paths` boundary contains the source (entire session
directory for FreeHand). This generic-only list persists independently from
the typed mapping, excludes exact paths and descendants, checks normalized
targets as well as direct paths, and does not override normal privacy rules
or authorize typed reads.

Migration: prefer source folders outside ordinary scan roots. Before enabling
or withdrawing a mapping, save a persistent generic exclusion using the
canonical absolute source path (not a mutable symlink alias), or its dedicated
session directory. Keep the exclusion after mapping removal, including when
the media setting is disabled; do not place copies or hard links to raw
transcripts in generic scan roots. The generic path boundary is not a
filesystem sandbox. If migrating a prior overlapping setup, configure the
boundary first, run an authorized full reconciliation in an isolated copy,
and verify withdrawn records and raw file representations are absent from
search before any live deployment. Backups/physical storage remain a separate
retention concern. No general filename blacklist is used. The adapter
rejects ambiguous atlas roots and unregistered nested repositories; no
home/unknown-project guessing. Timestamp changes invalidate turn fingerprints.
A vector retrieval regression uses deterministic mock vectors; this proves
local index/filter/pruning plumbing, not semantic model quality or latency. Existing Codex
summary adapters remain independent and unchanged. Source paths and timestamps
are local metadata. Pattern-based redaction cannot identify every possible
secret, and user or assistant text may itself contain sensitive material.
Review files and project bindings before enabling imports.

## Deterministic evaluation

The synthetic benchmark uses a Harness2-inspired propose, probe, compose
iteration. It does not run official Harness2 or model-backed trials. The
baseline uses the same collection path with the new source list empty,
equivalent to the original collection for these synthetic inputs. Coverage
checks exact file locators. Freshness checks timestamp ordering of conflicting
statements, without resolving them. Latency measures collection only.

```sh
PYTHONPATH="$PWD/src" python eval/local_transcript_benchmark.py
PYTHONPATH="$PWD/src" python -m pytest -q
```

The benchmark creates and removes synthetic fixtures in the current directory.
Use an isolated HOME and configuration when running the full test suite.

## Local-only privacy boundary and derived artifacts

The typed descriptor reader rejects files with multiple hardlinks, including
the FreeHand ownership sidecar. When a typed mapping or persistent generic
exclusion is configured, ordinary generic collection also skips multiply
linked files, even at alternate names outside the excluded path. Keep the
generic exclusions after withdrawal to preserve this independent safeguard.
This deliberately sacrifices ordinary multiply-linked files under the pilot
policy. Text/code/Markdown additionally check open descriptors. Do not make
raw copies into generic roots; links removed from their original path,
concurrent hostile filesystem replacement, generic PDF/image readers, and
raw copies are not a general filesystem sandbox or data-loss-prevention
guarantee. Run full reconciliation to remove old generic aliases already
indexed before enabling this boundary.

If typed mappings or typed documents are present, the whole embedding stage
refuses external providers and nonliteral loopback endpoints. Use a numeric
loopback Ollama URL such as `http://127.0.0.1:11434`; even a host called
`localhost` is not accepted as a substitute. The default loopback HTTP
client bypasses environment proxy settings and refuses redirects. On refusal
the lexical index remains usable and the sync reports
`local_transcript_embedding_requires_numeric_loopback`. This prevents
accidental egress through the selected embedding endpoint; the process
listening on loopback must itself be trusted and network-isolated for a
stronger guarantee. No claim is made about OS-level egress controls, manually
exported data, or application-level access authorization.

LEANN export/build is disabled for a corpus with explicit transcript
mappings, retained independent exclusions, or residual typed transcript
rows. This conservative pilot gate avoids creating a second derived corpus
that could retain withdrawn material. Existing LEANN corpora/indexes from
earlier versions are **not** automatically erased or considered safe;
inventory them and obtain authorization to remove/rebuild them before a
production rollout. Prefer a fresh scratch data directory. Backups, cached
embeddings, SQLite deleted pages and physical storage require separate
retention/secure-erasure policy.
