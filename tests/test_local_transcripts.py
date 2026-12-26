"""Synthetic opt-in transcript imports. No harness home access."""
import json
from pathlib import Path

import pytest

from chittam.models import AppConfig, CanonicalRepo
from chittam.adapters import collect_all_documents


def fixture(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    atlas = {"p": CanonicalRepo(project_id="p", family="p", name="p", path=str(root))}
    return root, atlas


def test_opt_in_exact_sources(tmp_path):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    path = tmp_path / "pi.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in [
        {"type": "session", "cwd": str(root), "id": "s", "timestamp": "2025-01-01T00:00:00Z"},
        {"type": "message", "message": {"role": "user", "content": "hello"}},
        {"type": "message", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hidden"}, {"type": "text", "text": "answer sk-abcdefghijklmnopqrst"}]}},
        {"type": "message", "message": {"role": "tool", "content": "poison"}},
    ]))
    cfg = AppConfig()
    assert load_local_transcripts(cfg, atlas) == []
    cfg = AppConfig(local_transcripts=[{"harness": "pi", "path": str(path), "project_id": "p"}])
    docs = load_local_transcripts(cfg, atlas)
    assert [d.uri for d in docs] == [f"{path}#line=2", f"{path}#line=3"]
    body = str([d.model_dump() for d in docs])
    assert "hidden" not in body and "poison" not in body and "abcdefghijklmnopqrst" not in body
    assert all(d.project_id == "p" for d in docs)


def write_source(base, harness, cwd):
    if harness == "freehand":
        folder = base / "session"
        folder.mkdir()
        (folder / "session.json").write_text(json.dumps({
            "id": "s", "cwd": str(cwd), "project": "ignored", "created": "2025-01-01T00:00:00Z",
            "interactive": True, "title": "hidden title",
        }))
        path = folder / "transcript.json"
        path.write_text(json.dumps({"items": [
            {"type": "message", "role": "developer", "content": [{"type": "text", "text": "hidden"}]},
            {"type": "message", "role": "user", "content": [{"type": "text", "text": "question"}]},
            {"type": "message", "role": "assistant", "content": [
                {"type": "reasoning", "text": "hidden"}, {"type": "text", "text": "answer"}]},
            {"type": "function", "role": "assistant", "content": [{"type": "text", "text": "poison"}]},
        ]}))
        (folder / "journal.json").write_text("poison")
        (folder / "transcript.json.bak").write_text("poison")
        return path
    path = base / (harness + ".jsonl")
    if harness == "pi":
        rows = [{"type": "session", "id": "s", "cwd": str(cwd)},
                {"type": "message", "message": {"role": "user", "content": "question"}},
                {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": "answer"}]}}]
    else:
        rows = [{"type": "session_meta", "payload": {"id": "s", "cwd": str(cwd)}},
                {"type": "response_item", "payload": {"type": "message", "role": "user",
                 "content": [{"type": "input_text", "text": "question"}]}},
                {"type": "response_item", "payload": {"type": "message", "role": "assistant",
                 "content": [{"type": "reasoning", "text": "hidden"}, {"type": "output_text", "text": "answer"}]}},
                {"type": "event_msg", "payload": {"type": "agent_message", "message": "duplicate"}},
                {"type": "response_item", "payload": {"type": "function_call_output", "output": "poison"}}]
    path.write_text("\n".join(map(json.dumps, rows)))
    return path


@pytest.mark.parametrize("harness", ["pi", "freehand", "codex"])
def test_formats_and_isolation(tmp_path, harness):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, harness, root)
    source = {"harness": harness, "path": str(path), "project_id": "p"}
    cfg = AppConfig(local_transcripts=[source])
    docs = load_local_transcripts(cfg, atlas)
    ordinals = [2, 3] if harness != "freehand" else [2, 3]
    locator = "item" if harness == "freehand" else "line"
    assert [d.uri for d in docs] == [f"{path}#{locator}={n}" for n in ordinals]
    assert [d.l0_summary for d in docs] == ["question", "answer"]
    assert "hidden" not in str([d.model_dump() for d in docs])
    assert load_local_transcripts(AppConfig(local_transcripts=[{**source, "project_id": "other"}]), atlas) == []
    assert load_local_transcripts(cfg, {}) == []
    cfg.privacy.exclude_path_globs.append(str(path))
    assert load_local_transcripts(cfg, atlas) == []


@pytest.mark.parametrize("harness", ["pi", "freehand", "codex"])
def test_symlinks_and_unknown_formats(tmp_path, harness):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, harness, root)
    linkdir = tmp_path / "link"
    linkdir.symlink_to(path.parent, target_is_directory=True)
    cfg = AppConfig(local_transcripts=[{"harness": harness, "path": str(linkdir / path.name), "project_id": "p"}])
    assert load_local_transcripts(cfg, atlas) == []
    path.write_text('{"unknown": true}')
    cfg = AppConfig(local_transcripts=[{"harness": harness, "path": str(path), "project_id": "p"}])
    assert load_local_transcripts(cfg, atlas) == []


def test_changed_source_and_foreign_cwd(tmp_path):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, "pi", root)
    cfg = AppConfig(local_transcripts=[{"harness": "pi", "path": str(path), "project_id": "p"}])
    before = load_local_transcripts(cfg, atlas)
    path.write_text(path.read_text().replace("answer", "revised"))
    after = load_local_transcripts(cfg, atlas)
    assert before[1].doc_id == after[1].doc_id
    assert before[1].sha256 != after[1].sha256
    path.write_text(path.read_text().replace(str(root), str(tmp_path / "private")))
    assert load_local_transcripts(cfg, atlas) == []


def test_collection_entrypoint_and_private_nested_repo(tmp_path):
    root, atlas = fixture(tmp_path)
    private = root / "private"
    private.mkdir()
    atlas["secret"] = CanonicalRepo(project_id="secret", family="secret", name="secret", path=str(private))
    path = write_source(tmp_path, "pi", private)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(
        local_transcripts=[{"harness": "pi", "path": str(path), "project_id": "p"}],
        privacy={"scan_roots": []},
        harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                   "claude_projects_dir": missing, "claude_history_path": missing},
    )
    docs, stats = collect_all_documents(cfg, atlas)
    assert not docs and not stats.errors


def test_freehand_session_symlink_rejected(tmp_path):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, "freehand", root)
    session = path.parent / "session.json"
    target = tmp_path / "other.json"
    session.rename(target)
    session.symlink_to(target)
    cfg = AppConfig(local_transcripts=[{"harness": "freehand", "path": str(path), "project_id": "p"}])
    assert load_local_transcripts(cfg, atlas) == []


def test_freehand_observed_text_formats(tmp_path):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    folder = tmp_path / "fresh-freehand"
    folder.mkdir()
    path = folder / "transcript.json"
    (folder / "session.json").write_text(json.dumps({"id": "heldout", "cwd": str(root), "created": "2026-12-26T12:00:00Z"}))
    path.write_text(json.dumps({"items": [
        {"type": "message", "role": "user", "content": "user plain evidence"},
        {"type": "message", "role": "assistant", "content": "assistant plain evidence"},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "user typed evidence"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "assistant typed evidence"}, {"type": "reasoning", "text": "PRIVATE_REASONING"}]},
        {"type": "message", "role": "developer", "content": "PRIVATE_DEVELOPER"},
    ]}))
    cfg = AppConfig(local_transcripts=[{"harness": "freehand", "path": str(path), "project_id": "p"}])
    docs = load_local_transcripts(cfg, atlas)
    assert len(docs) == 4
    assert {d.metadata['record_ordinal'] for d in docs} == {1, 2, 3, 4}
    assert 'PRIVATE_' not in str([d.model_dump() for d in docs])


@pytest.mark.parametrize("harness", ["freehand", "pi", "codex"])
def test_explicit_transcript_overlap(tmp_path, harness):
    root, atlas = fixture(tmp_path)
    path = write_source(root, harness, root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(privacy={"scan_roots": [str(root)]}, harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing, "claude_projects_dir": missing, "claude_history_path": missing}, local_transcripts=[{"harness": harness, "path": str(path), "project_id": "p"}])
    # Without a persistent boundary the typed import fails closed.
    denied, stats = collect_all_documents(cfg, atlas)
    assert not denied and not stats.errors
    cfg.generic_scan_exclude_paths = [str(path.parent if harness == "freehand" else path)]
    docs, stats = collect_all_documents(cfg, atlas)
    assert not stats.errors
    assert len(docs) == 2
    assert all(d.uri.startswith(str(path) + "#") for d in docs)
    assert "poison" not in str([d.model_dump() for d in docs])
    # Keep the generic boundary even when the typed mapping is withdrawn.
    cfg.local_transcripts.clear()
    docs, stats = collect_all_documents(cfg, atlas)
    assert not docs and not stats.errors


def test_local_transcript_refresh_contract(tmp_path):
    """Real indexer and local FTS: corrections, omission, withdrawal, no raw ingestion."""
    from chittam.atlas import save_atlas
    from chittam.indexer import sync_memory, sync_changed_paths
    from chittam.store import ChittamStore

    root, atlas = fixture(tmp_path)
    source = write_source(root, "freehand", root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path / "data"), config_dir=str(tmp_path / "config"),
                    atlas_refresh_hours=0, enable_leann_bridge=False,
                    privacy={"scan_roots": [str(root)]},
                    generic_scan_exclude_paths=[str(source.parent)],
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing},
                    local_transcripts=[{"harness": "freehand", "path": str(source), "project_id": "p"}])
    cfg.atlas_path.parent.mkdir(parents=True, exist_ok=True)
    save_atlas(atlas, cfg.atlas_path)
    options = {"skip_embeddings": True, "skip_vision": True}
    first = sync_memory(cfg, **options)
    assert not first.errors
    with ChittamStore(cfg) as store:
        hits = store.search("answer", project_id="p")
        assert hits and all(h.uri.startswith(str(source) + "#item=") for h in hits)
        assert not store.search("poison", project_id="p")
        assert not store.search("answer", project_id="foreign")
        old_hit = hits[0]
    first_payload = json.loads(source.read_text())
    first_payload["items"][2]["timestamp"] = "2025-02-01T00:00:00Z"
    source.write_text(json.dumps(first_payload))
    sync_changed_paths(cfg, [str(source)], **options)
    with ChittamStore(cfg) as store:
        from datetime import datetime
        assert datetime.fromisoformat(store.get_document(old_hit.doc_id).updated_at) == datetime.fromisoformat("2025-02-01T00:00:00+00:00")
    # A correction and removal must also remove stale FTS evidence.
    first_payload["items"] = [{"type": "message", "role": "assistant", "content": "revised sapphire"}]
    source.write_text(json.dumps(first_payload))
    sync_changed_paths(cfg, [source], **options)
    with ChittamStore(cfg) as store:
        assert not store.search("answer", project_id="p")
        assert not store.search("question", project_id="p")
        assert store.search("sapphire", project_id="p")[0].uri.endswith("#item=1")
    before_delete = source.read_text()
    source.unlink()
    sync_changed_paths(cfg, [source], **options)
    with ChittamStore(cfg) as store:
        assert not store.search("sapphire", project_id="p")
    source.write_text(before_delete)
    sync_changed_paths(cfg, [source], **options)
    with ChittamStore(cfg) as store:
        assert store.search("sapphire", project_id="p")
    # Withdraw the mapping while keeping its persistent generic exclusion;
    # reload serialized config to prove the boundary is not transient state.
    cfg.local_transcripts.clear()
    cfg = AppConfig.model_validate_json(cfg.model_dump_json())
    assert not sync_memory(cfg, **options).errors
    with ChittamStore(cfg) as store:
        assert not store.search("sapphire", project_id="p")
        assert not store.search("poison", project_id="p")
    # Even an explicit watcher event must not re-import the raw document.
    sync_changed_paths(cfg, [source, source.parent / "session.json"], **options)
    with ChittamStore(cfg) as store:
        assert not store.search("sapphire", project_id="p")


def test_unregistered_nested_repo_and_ambiguous_roots_fail_closed(tmp_path):
    from chittam.adapters.local_transcripts import load_local_transcripts
    root, atlas = fixture(tmp_path)
    nested = root / "nested"
    nested.mkdir()
    (nested / ".git").mkdir()
    path = write_source(tmp_path, "pi", nested)
    cfg = AppConfig(local_transcripts=[{"harness": "pi", "path": str(path), "project_id": "p"}])
    assert not load_local_transcripts(cfg, atlas)
    path.write_text(path.read_text().replace(str(nested), str(root)))
    atlas["alias"] = CanonicalRepo(project_id="alias", family="alias", name="alias", path=str(root))
    assert not load_local_transcripts(cfg, atlas)


def test_vector_evidence_and_config_withdrawal(tmp_path):
    """Exercise actual vector index with deterministic mock semantic vectors (no model call)."""
    import numpy as np
    from chittam.atlas import save_atlas
    from chittam.indexer import sync_memory
    from chittam.store import ChittamStore

    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, "pi", root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path / "data"), config_dir=str(tmp_path / "config"),
                    atlas_refresh_hours=0, enable_leann_bridge=False,
                    privacy={"scan_roots": []},
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing},
                    local_transcripts=[{"harness": "pi", "path": str(path), "project_id": "p"}])
    cfg.atlas_path.parent.mkdir(parents=True, exist_ok=True)
    save_atlas(atlas, cfg.atlas_path)
    options = {"skip_embeddings": True, "skip_vision": True}
    assert not sync_memory(cfg, **options).errors
    with ChittamStore(cfg) as store:
        answer = store.search("answer", project_id="p")[0]
        question = store.search("question", project_id="p")[0]
        # Simulate two different semantic categories without relying on an LLM.
        store.upsert_chunk_embeddings([answer.chunk_id, question.chunk_id], "fixture",
                                      np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32))
        assert store.search("response", query_vec=[1, 0, 0], project_id="p")[0].uri == answer.uri
        assert not store.search("response", query_vec=[1, 0, 0], project_id="foreign")
    cfg.local_transcripts.clear()
    assert not sync_memory(cfg, **options).errors
    with ChittamStore(cfg) as store:
        assert not store.search("response", query_vec=[1, 0, 0], project_id="p")
        assert not store.search("answer", project_id="p")


def test_generic_boundary_normalizes_alias_and_does_not_disable_typed_permission(tmp_path):
    root, atlas = fixture(tmp_path)
    source = write_source(root, "freehand", root)
    alias = tmp_path / "alias"
    alias.symlink_to(source.parent, target_is_directory=True)
    from chittam.adapters.files import load_single_file_doc
    missing = str(tmp_path / "absent")
    cfg = AppConfig(privacy={"scan_roots": [str(root)]},
                    generic_scan_exclude_paths=[str(alias)],
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing},
                    local_transcripts=[{"harness": "freehand", "path": str(source), "project_id": "p"}])
    docs, stats = collect_all_documents(cfg, atlas)
    assert len(docs) == 2 and not stats.errors
    assert load_single_file_doc(source, cfg, atlas)[0] is None
    assert load_single_file_doc(alias / source.name, cfg, atlas)[0] is None
    cfg.local_transcripts.clear()
    assert not collect_all_documents(cfg, atlas)[0]
    # Generic exclusions are never an authorization to read secrets through typed import.
    cfg.local_transcripts = AppConfig(local_transcripts=[{"harness": "freehand", "path": str(source), "project_id": "p"}]).local_transcripts
    cfg.privacy.exclude_path_globs.append(str(source))
    assert not collect_all_documents(cfg, atlas)[0]


def test_explicit_watch_filter_and_scoped_reconciliation(tmp_path, monkeypatch):
    """Actual watcher loop, synthetic deterministic OS event batches and real store."""
    from watchfiles import Change
    import watchfiles
    from chittam.atlas import save_atlas
    from chittam.indexer import sync_memory
    from chittam.store import ChittamStore
    from chittam.watcher import run_watcher, build_watch_roots

    root, atlas = fixture(tmp_path)
    folder = tmp_path / ".sessions"
    folder.mkdir()
    source = write_source(folder, "freehand", root)
    sibling = source.parent / "unrelated.json"
    sibling.write_text('{"private":"unrelatedcanary"}')
    pi = write_source(folder, "pi", root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path / "data"), config_dir=str(tmp_path / "config"),
                    atlas_refresh_hours=0, enable_leann_bridge=False,
                    privacy={"scan_roots": []},
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing},
                    generic_scan_exclude_paths=[str(folder)],
                    local_transcripts=[{"harness": "freehand", "path": str(source), "project_id": "p"},
                                       {"harness": "pi", "path": str(pi), "project_id": "p"}])
    cfg.atlas_path.parent.mkdir(parents=True, exist_ok=True)
    save_atlas(atlas, cfg.atlas_path)
    assert build_watch_roots(cfg) == [folder]
    assert not sync_memory(cfg, skip_embeddings=True, skip_vision=True).errors
    # Unrelated source changes without an event must not get refreshed.
    pi.write_text(pi.read_text().replace("answer", "unrelatedrevision"))
    sidecar = source.parent / "session.json"
    contents = json.loads(sidecar.read_text())
    callbacks = []

    def events(*roots, **kwargs):
        assert roots == (str(folder),)
        f = kwargs["watch_filter"]
        assert f(Change.modified, str(source))
        assert f(Change.modified, str(sidecar))
        assert not f(Change.modified, str(sibling))
        assert not f(Change.modified, str(source.parent / "journal.json"))
        payload = {"items": [{"type": "message", "role": "assistant", "content": "watcherrevision"}]}
        source.write_text(json.dumps(payload))
        yield {(Change.modified, str(source)), (Change.modified, str(sidecar)), (Change.modified, str(sibling))}
        with ChittamStore(cfg) as store:
            assert store.search("watcherrevision", project_id="p")
            assert store.search("answer", project_id="p", source_harness="pi")
            assert not store.search("unrelatedrevision")
            assert not store.search("unrelatedcanary")
        # Ownership change must remove old records, then restoration reimports.
        sidecar.write_text(json.dumps({**contents, "cwd": str(tmp_path)}))
        yield {(Change.modified, str(sidecar))}
        with ChittamStore(cfg) as store:
            assert not store.search("watcherrevision")
        sidecar.write_text(json.dumps(contents))
        yield {(Change.modified, str(sidecar))}
        with ChittamStore(cfg) as store:
            assert store.search("watcherrevision")
        source.unlink()
        yield {(Change.deleted, str(source))}
        with ChittamStore(cfg) as store:
            assert not store.search("watcherrevision")
            assert store.search("answer", source_harness="pi")

    monkeypatch.setattr(watchfiles, "watch", events)
    run_watcher(cfg, skip_embeddings=True, skip_vision=True, debounce_ms=200, on_batch=callbacks.append)
    assert len(callbacks) == 4 and all(not s.errors for s in callbacks)


def test_native_watch_explicit_file_update_and_delete(tmp_path, monkeypatch):
    """Real watchfiles OS stream, only a disposable parent and scratch DB."""
    import threading
    import queue
    import watchfiles
    from chittam.atlas import save_atlas
    from chittam.store import ChittamStore
    from chittam.watcher import run_watcher

    root, atlas = fixture(tmp_path)
    folder = tmp_path / ".isolated-transcripts"
    folder.mkdir()
    source = write_source(folder, "pi", root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path / "data"), config_dir=str(tmp_path / "config"),
                    atlas_refresh_hours=0, enable_leann_bridge=False,
                    privacy={"scan_roots": []},
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing},
                    generic_scan_exclude_paths=[str(folder)],
                    local_transcripts=[{"harness": "pi", "path": str(source), "project_id": "p"}])
    cfg.atlas_path.parent.mkdir(parents=True, exist_ok=True)
    save_atlas(atlas, cfg.atlas_path)

    real_watch = watchfiles.watch
    ready = threading.Event()
    stop = threading.Event()
    results = queue.Queue()

    def watch_ready(*roots, **options):
        for batch in real_watch(*roots, **options, rust_timeout=250, yield_on_timeout=True):
            ready.set()
            yield batch

    monkeypatch.setattr(watchfiles, "watch", watch_ready)

    def worker():
        try:
            run_watcher(cfg, skip_embeddings=True, skip_vision=True,
                        debounce_ms=200, stop_event=stop, on_batch=results.put)
        except BaseException as exc:
            results.put(exc)
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert ready.wait(6), "OS watcher did not initialize"
        (folder / "unrelated.json").write_text('{"fixture":"unrelatedcanary"}')
        source.write_text(source.read_text().replace("answer", "nativewatchrevision"))
        first = results.get(timeout=8)
        assert not isinstance(first, BaseException) and not first.errors
        with ChittamStore(cfg) as store:
            assert store.search("nativewatchrevision")
            assert not store.search("unrelatedcanary")
        source.unlink()
        second = results.get(timeout=8)
        assert not isinstance(second, BaseException) and not second.errors
        with ChittamStore(cfg) as store:
            assert not store.search("nativewatchrevision")
    finally:
        stop.set()
        thread.join(timeout=6)
        assert not thread.is_alive()


def test_hardlink_alias_denied_after_withdrawal_and_pruned(tmp_path):
    import os
    from chittam.atlas import save_atlas
    from chittam.indexer import sync_memory, sync_changed_paths
    from chittam.store import ChittamStore
    from chittam.adapters.files import load_single_file_doc

    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, "freehand", root)
    alias = root / "different.md"
    os.link(path, alias)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path / "data"), config_dir=str(tmp_path / "config"),
                    enable_leann_bridge=False, atlas_refresh_hours=0,
                    privacy={"scan_roots":[str(root)]},
                    harnesses={"antigravity_brain_dir": missing, "codex_home_dir": missing,
                               "claude_projects_dir": missing, "claude_history_path": missing})
    cfg.atlas_path.parent.mkdir(parents=True)
    save_atlas(atlas, cfg.atlas_path)
    options = {"skip_embeddings": True, "skip_vision": True}
    # Earlier permissive policy could have indexed the raw alias.
    sync_memory(cfg, **options)
    with ChittamStore(cfg) as store:
        assert store.search("poison")
    cfg.generic_scan_exclude_paths = [str(path.parent)]
    cfg.local_transcripts = AppConfig(local_transcripts=[{"harness":"freehand","path":str(path),"project_id":"p"}]).local_transcripts
    sync_memory(cfg, **options)
    with ChittamStore(cfg) as store:
        assert not store.search("poison") and not store.search("answer")
    cfg.local_transcripts.clear()
    cfg = AppConfig.model_validate_json(cfg.model_dump_json())
    assert load_single_file_doc(alias, cfg, atlas)[0] is None
    sync_changed_paths(cfg, [alias], **options)
    sync_memory(cfg, **options)
    with ChittamStore(cfg) as store:
        assert not store.search("poison")
    # Non-multiply-linked ordinary files remain available.
    (root / "regular.md").write_text("regularfixturecontent")
    sync_memory(cfg, **options)
    with ChittamStore(cfg) as store:
        assert store.search("regularfixturecontent")


@pytest.mark.parametrize("harness", ["pi", "codex", "freehand"])
def test_transcript_blocks_remote_embedding_and_leann_after_mapping_withdrawal(tmp_path, monkeypatch, harness):
    from chittam import indexer
    from chittam.atlas import save_atlas
    from chittam.store import ChittamStore
    from chittam.models import SyncStats
    from chittam.providers import is_numeric_loopback_url

    root, atlas = fixture(tmp_path)
    path = write_source(tmp_path, harness, root)
    missing = str(tmp_path / "absent")
    cfg = AppConfig(data_dir=str(tmp_path/"data"),config_dir=str(tmp_path/"config"),
                    atlas_refresh_hours=0, privacy={"scan_roots":[]},
                    harnesses={"antigravity_brain_dir":missing,"codex_home_dir":missing,
                               "claude_projects_dir":missing,"claude_history_path":missing},
                    generic_scan_exclude_paths=[str(path.parent if harness=="freehand" else path)],
                    local_transcripts=[{"harness":harness,"path":str(path),"project_id":"p"}])
    cfg.atlas_path.parent.mkdir(parents=True)
    save_atlas(atlas,cfg.atlas_path)
    def denied(*args, **kwargs):
        raise AssertionError("Network provider or LEANN probe must not be created")
    monkeypatch.setattr(indexer, "build_embedding_provider", denied)
    monkeypatch.setattr(indexer, "_find_leann_cli", denied)
    cfg.local_provider.ollama_base_url="https://remote.invalid"
    assert not is_numeric_loopback_url(cfg.local_provider.ollama_base_url)
    assert not is_numeric_loopback_url("http://localhost:11434")
    assert not is_numeric_loopback_url("http://127.0.0.1:11434@remote.invalid")
    assert is_numeric_loopback_url("http://127.0.0.1:11434")
    stats=indexer.sync_memory(cfg,skip_vision=True)
    assert stats.errors == ["local_transcript_embedding_requires_numeric_loopback"]
    path.write_text(path.read_text().replace("answer", "remote blocked revision"))
    stats=indexer.sync_changed_paths(cfg,[path],skip_vision=True)
    assert stats.errors == ["local_transcript_embedding_requires_numeric_loopback"]
    with ChittamStore(cfg) as store:
        assert store.has_local_transcript_documents()
        assert store.search("revision")
        # Stale typed content recognized independently of both current config lists.
        cfg.local_transcripts.clear()
        retained=cfg.generic_scan_exclude_paths.copy()
        cfg.generic_scan_exclude_paths.clear()
        stats=SyncStats()
        indexer._run_embedding_stage(cfg,store,stats,use_external=True)
        assert stats.errors == ["local_transcript_embedding_requires_numeric_loopback"]
        assert indexer.build_leann_export(cfg,store)["reason"] == "local_transcript_policy_disables_leann"
        cfg.generic_scan_exclude_paths=retained
    indexer.sync_memory(cfg,skip_embeddings=True,skip_vision=True)
    with ChittamStore(cfg) as store:
        assert not store.search("revision")
        assert indexer.build_leann_export(cfg,store)["reason"] == "local_transcript_policy_disables_leann"
        assert not (Path(cfg.data_dir)/"leann_corpus.jsonl").exists()


def test_local_embedding_client_bypasses_environment_proxy(monkeypatch):
    import httpx
    from chittam.providers import OllamaEmbeddingProvider
    seen={}
    class MockClient:
        def __init__(self, **kwargs): seen.update(kwargs)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, url, json):
            seen["url"] = url
            return httpx.Response(200,json={"embeddings":[[1.,0.]]},request=httpx.Request("POST",url))
    monkeypatch.setattr(httpx,"Client",MockClient)
    p=OllamaEmbeddingProvider(base_url="http://127.0.0.1:11434",embedding_dim=2)
    p.embed_texts(["synthetic fixture"])
    assert seen["trust_env"] is False and seen["follow_redirects"] is False
    assert seen["url"] == "http://127.0.0.1:11434/api/embed"
