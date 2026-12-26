"""Harness2-inspired deterministic propose/probe/compose evaluation.

Uses only temporary synthetic files. The baseline is the existing collection
path with the new opt-in list empty, equivalent for these sources to ffea6c4.
This measures exact source coverage, not semantic search ranking.
"""
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

from chittam.adapters import collect_all_documents
from chittam.models import AppConfig, CanonicalRepo


def run(base):
    root = base / "owned"
    root.mkdir()
    private = base / "private"
    private.mkdir()
    atlas = {"owned": CanonicalRepo(project_id="owned", family="owned", name="owned", path=str(root))}
    sources = []
    expected = set()
    for harness in ("pi", "freehand", "codex"):
        old = "synthetic setting is amber"
        new = "synthetic setting is violet"
        poison = "PRIVATE_TOOL_SENTINEL"
        path = base / (harness + ".jsonl")
        if harness == "pi":
            rows = [{"type": "session", "id": "p", "cwd": str(root), "timestamp": "2025-01-01T00:00:00Z"},
                    {"type": "message", "timestamp": "2025-01-01T00:00:00Z", "message": {"role": "user", "content": old}},
                    {"type": "message", "timestamp": "2025-02-01T00:00:00Z", "message": {"role": "assistant", "content": new + " sk-abcdefghijklmnopqrst"}},
                    {"type": "message", "message": {"role": "tool", "content": poison}}]
            path.write_text("\n".join(map(json.dumps, rows)))
            loc = "line"
        elif harness == "codex":
            rows = [{"type": "session_meta", "payload": {"id": "c", "cwd": str(root)}},
                    {"type": "response_item", "timestamp": "2025-01-01T00:00:00Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": old}]}},
                    {"type": "response_item", "timestamp": "2025-02-01T00:00:00Z", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": new + " sk-abcdefghijklmnopqrst"}]}},
                    {"type": "event_msg", "payload": {"message": poison}}]
            path.write_text("\n".join(map(json.dumps, rows)))
            loc = "line"
        else:
            folder = base / "freehand"
            folder.mkdir()
            path = folder / "transcript.json"
            (folder / "session.json").write_text(json.dumps({"id": "f", "cwd": str(root), "created": "2025-01-01T00:00:00Z"}))
            path.write_text(json.dumps({"items": [
                {"type": "message", "role": "user", "timestamp": "2025-01-01T00:00:00Z", "content": [{"type": "text", "text": old}]},
                {"type": "message", "role": "assistant", "timestamp": "2025-02-01T00:00:00Z", "content": [{"type": "text", "text": new + " sk-abcdefghijklmnopqrst"}]},
                {"type": "function", "role": "assistant", "content": [{"type": "text", "text": poison}]}]}))
            loc = "item"
        sources.append({"harness": harness, "path": str(path), "project_id": "owned"})
        first = 1 if loc == "item" else 2
        expected.update(f"{path}#{loc}={n}" for n in (first, first + 1))
    foreign = base / "foreign.jsonl"
    foreign.write_text(json.dumps({"type": "session", "id": "x", "cwd": str(private)}) + "\n" +
                       json.dumps({"type": "message", "message": {"role": "user", "content": "PRIVATE_PROJECT_SENTINEL"}}))
    sources.append({"harness": "pi", "path": str(foreign), "project_id": "owned"})

    def config(enabled):
        missing = str(base / "absent")
        return AppConfig(
            local_transcripts=sources if enabled else [],
            privacy={"scan_roots": []},
            harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                       "claude_projects_dir": missing, "claude_history_path": missing},
        )

    for name, enabled in (("baseline", False), ("candidate", True)):
        cfg = config(enabled)
        times = []
        for _ in range(20):
            start = time.perf_counter()
            docs, stats = collect_all_documents(cfg, atlas)
            times.append((time.perf_counter() - start) * 1000)
        assert not stats.errors, stats.errors
        actual = {d.uri for d in docs}
        serialized = str([d.model_dump() for d in docs])
        unsafe = any(s in serialized for s in ("PRIVATE_TOOL_SENTINEL", "PRIVATE_PROJECT_SENTINEL", "sk-abcdefghijklmnopqrst"))
        pairs = sum(1 for a in docs for b in docs if a.uri.rsplit("=", 1)[0] == b.uri.rsplit("=", 1)[0]
                    and "amber" in a.l0_summary and "violet" in b.l0_summary and a.updated_at < b.updated_at)
        print(f"{name}: exact={len(actual & expected)}/{len(expected)} conflict_fresh_pairs={pairs}/3 "
              f"unsafe={unsafe} median_ms={statistics.median(times):.3f} max_ms={max(times):.3f}")
        assert not unsafe
        if enabled:
            assert actual == expected and pairs == 3


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="transcript-bench-", dir=Path.cwd()) as tmp:
        run(Path(tmp).resolve())
