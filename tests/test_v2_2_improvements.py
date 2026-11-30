"""Regression and feature tests for Chittam v0.2.2 hygiene, bloat guards, and usability."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from chittam import mcp_server
from chittam.adapters import load_antigravity_docs, load_file_docs
from chittam.atlas import discover_git_repos, save_atlas
from chittam.cli import app as cli_app
from chittam.doctor import run_doctor
from chittam.models import (
    AppConfig,
    CanonicalRepo,
    ChunkRecord,
    DocumentRecord,
    HarnessesConfig,
    MediaType,
    PrivacyPolicy,
    RepoTier,
)
from chittam.rules import install_rules, uninstall_rules
from chittam.store import ChittamStore


def _isolated_cfg(tmp_path: Path, scan_roots: list[str] | None = None) -> tuple[AppConfig, Path]:
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        data_dir=str(data_dir),
        config_dir=str(config_dir),
        enable_leann_bridge=False,
        privacy=PrivacyPolicy(scan_roots=scan_roots or []),
        harnesses=HarnessesConfig(
            antigravity_mcp_path=str(tmp_path / "no-ag.json"),
            codex_config_path=str(tmp_path / "no-codex.toml"),
            claude_config_path=str(tmp_path / "no-claude.json"),
            antigravity_rules_path=str(tmp_path / "no-GEMINI.md"),
            antigravity_rules_dir=str(tmp_path / "no-ag-rules"),
            claude_rules_path=str(tmp_path / "no-CLAUDE.md"),
            codex_rules_path=str(tmp_path / "no-AGENTS.md"),
            antigravity_brain_dir=str(tmp_path / "no-ag-brain"),
            codex_home_dir=str(tmp_path / "no-codex-home"),
            claude_projects_dir=str(tmp_path / "no-claude-proj"),
            claude_history_path=str(tmp_path / "no-claude-hist.jsonl"),
        ),
    )
    cfg_path = config_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    return cfg, cfg_path


def _init_git_repo(repo_dir: Path, remote_url: str | None = None, days_ago: int = 1) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(repo_dir)], check=True, capture_output=True)
    (repo_dir / "README.md").write_text(f"# {repo_dir.name}\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "README.md"], check=True, capture_output=True)
    iso = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_AUTHOR_DATE": iso,
        "GIT_COMMITTER_DATE": iso,
    }
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-m", "init"], check=True, capture_output=True, env=env)
    if remote_url:
        subprocess.run(
            ["git", "-C", str(repo_dir), "remote", "add", "origin", remote_url],
            check=True,
            capture_output=True,
        )


def test_noise_guards_loose_code_cap_and_chunk_cap(tmp_path: Path) -> None:
    root = tmp_path / "Docs"
    (root / "tests" / "cassettes").mkdir(parents=True)
    (root / "site-packages" / "pkg").mkdir(parents=True)
    (root / "loose").mkdir(parents=True)

    # Generated protobuf & noise dirs must be skipped
    (root / "loose" / "service_pb2.py").write_text("class Descriptor: pass\n", encoding="utf-8")
    (root / "loose" / "service_pb2.pyi").write_text("class Descriptor: ...\n", encoding="utf-8")
    (root / "loose" / "service_pb2_grpc.py").write_text("class Stub: pass\n", encoding="utf-8")
    (root / "tests" / "cassettes" / "http_replay.yaml").write_text("interactions: []\n", encoding="utf-8")
    (root / "site-packages" / "pkg" / "mod.py").write_text("def vendored(): pass\n", encoding="utf-8")

    # Oversized YAML (>150 KB) skipped
    (root / "loose" / "huge_dump.yaml").write_text("key: value\n" * 20_000, encoding="utf-8")
    (root / "loose" / "small.yaml").write_text("name: chittam\n", encoding="utf-8")

    # Loose non-repo code files capped at max_loose_code_files_per_root
    for i in range(6):
        (root / "loose" / f"helper_{i}.py").write_text(f"def fn_{i}():\n    return {i}\n", encoding="utf-8")

    # Long markdown capped at max_chunks_per_doc
    long_md = "\n\n".join(f"## Section {i}\n" + ("word " * 120) for i in range(15))
    (root / "loose" / "long_guide.md").write_text(long_md, encoding="utf-8")

    cfg, _ = _isolated_cfg(tmp_path, scan_roots=[str(root)])
    cfg.privacy.max_loose_code_files_per_root = 3
    cfg.privacy.max_chunks_per_doc = 4

    docs = load_file_docs(cfg, atlas={})
    uris = {d.uri for d in docs}
    assert not any("_pb2" in u for u in uris)
    assert not any("cassettes" in u for u in uris)
    assert not any("site-packages" in u for u in uris)
    assert str(root / "loose" / "huge_dump.yaml") not in uris
    assert str(root / "loose" / "small.yaml") in uris

    code_docs = [d for d in docs if d.media_type == MediaType.CODE]
    assert len(code_docs) == 3

    md_doc = next(d for d in docs if d.uri == str(root / "loose" / "long_guide.md"))
    assert len(md_doc.chunks) == 4


def test_shared_remote_url_unifies_atlas_family(tmp_path: Path) -> None:
    ws = tmp_path / "Projects"
    _init_git_repo(ws / "site-main", remote_url="git@github.com:org/company-web.git")
    _init_git_repo(ws / "site-redesign", remote_url="https://github.com/org/company-web.git")
    _init_git_repo(ws / "standalone-app", remote_url="git@github.com:org/standalone-app.git")

    cfg, _ = _isolated_cfg(tmp_path, scan_roots=[str(ws)])
    repos = discover_git_repos(cfg)
    assert repos["site-main"].family == "company-web"
    assert repos["site-redesign"].family == "company-web"
    assert repos["standalone-app"].family == "standalone-app"


def test_antigravity_workspace_vote_beats_memory_hub_reads(tmp_path: Path) -> None:
    hub_repo = tmp_path / "memory-hub"
    app_repo = tmp_path / "Projects" / "target-app"
    hub_repo.mkdir(parents=True)
    app_repo.mkdir(parents=True)
    atlas = {
        "memory-hub": CanonicalRepo(
            project_id="memory-hub",
            family="memory-hub",
            name="memory-hub",
            path=str(hub_repo),
            tier=RepoTier.ACTIVE,
        ),
        "target-app": CanonicalRepo(
            project_id="target-app",
            family="target-app",
            name="target-app",
            path=str(app_repo),
            tier=RepoTier.ACTIVE,
        ),
    }

    brain = tmp_path / "brain"
    conv = brain / "conv-ws-priority"
    logs = conv / ".system_generated" / "logs"
    logs.mkdir(parents=True)

    turns = [
        {"step_index": 0, "type": "SYSTEM_MESSAGE", "source": "SYSTEM", "content": f"Active Workspaces:\n- {app_repo}"},
        {"step_index": 1, "type": "USER_INPUT", "source": "USER_EXPLICIT", "content": "Fix target-app bug"},
        {
            "step_index": 2,
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "tool_calls": [
                {"name": "read_file", "args": {"Path": str(hub_repo / "MEMORY.md")}},
                {"name": "read_file", "args": {"Path": str(hub_repo / "PRIORITIES.md")}},
                {"name": "read_file", "args": {"Path": str(hub_repo / "DECISIONS.md")}},
                {"name": "read_file", "args": {"Path": str(hub_repo / "STRATEGY.md")}},
            ],
            "content": "Checked memory-hub and fixed target-app.",
        },
    ]
    (logs / "transcript.jsonl").write_text("\n".join(json.dumps(t) for t in turns), encoding="utf-8")

    cfg, _ = _isolated_cfg(tmp_path)
    cfg.harnesses.antigravity_brain_dir = str(brain)
    docs = load_antigravity_docs(cfg, atlas)
    assert len(docs) == 1
    assert docs[0].project_id == "target-app"


def test_case_insensitive_decisions_and_compact_mcp_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, cfg_path = _isolated_cfg(tmp_path)
    atlas = {
        "MyApp": CanonicalRepo(
            project_id="MyApp",
            family="myapp",
            name="MyApp",
            path=str(tmp_path / "MyApp"),
            tier=RepoTier.ACTIVE,
        )
    }
    save_atlas(atlas, cfg.atlas_path)

    with ChittamStore(cfg) as store:
        d1 = store.record_decision("myapp", "Storage", "Use SQLite v1.")
        d2 = store.record_decision("MyApp", "storage", "Use SQLite v2.")
        active = store.list_decisions(project_id="MYAPP", active_only=True)
        assert [d.decision_id for d in active] == [d2.decision_id]
        all_decs = store.list_decisions(project_id="myapp", active_only=False)
        assert {d.decision_id for d in all_decs} == {d1.decision_id, d2.decision_id}

        store.upsert_document(
            DocumentRecord(
                doc_id="doc:long",
                uri="/tmp/MyApp/notes.md",
                source_harness="files",
                media_type=MediaType.MARKDOWN,
                project_id="MyApp",
                canonical_tier=RepoTier.ACTIVE,
                title="notes.md",
                l0_summary="Summary " * 30,
                sha256="sha_long",
                updated_at="2026-11-29T00:00:00Z",
                metadata={"symbol_name": "main", "artifact": None},
                chunks=[
                    ChunkRecord(
                        chunk_id="doc:long#c0",
                        doc_id="doc:long",
                        chunk_index=0,
                        contextual_header="[MyApp | active | notes.md]",
                        content="TokenAlpha " + ("padding text " * 30),
                        token_estimate=50,
                    )
                ],
            )
        )

    monkeypatch.setenv("CHITTAM_CONFIG", str(cfg_path))
    mcp_server._reset_caches()
    try:
        dec_out = mcp_server.record_decision("myapp", "theme", "Dark mode default.")
        assert dec_out["decision"]["project_id"] == "MyApp"

        compact_res = mcp_server.memory_search("TokenAlpha", media_type="markdown")
        hit = next(r for r in compact_res["results"] if r["doc_id"] == "doc:long")
        assert len(hit["snippet"]) <= 220
        assert len(hit["l0_summary"]) <= 120
        assert hit["metadata"].get("symbol_name") == "main"
        assert "artifact" not in hit["metadata"]

        full_res = mcp_server.memory_search("TokenAlpha", media_type="markdown", compact=False)
        full_hit = next(r for r in full_res["results"] if r["doc_id"] == "doc:long")
        assert len(full_hit["snippet"]) > 220
    finally:
        mcp_server._reset_caches()


def test_rules_model_decision_frontmatter_and_install_cli_and_doctor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ag_rules_dir = tmp_path / "gemini_config" / "rules"
    ag_rules_dir.mkdir(parents=True)
    cfg, cfg_path = _isolated_cfg(tmp_path)
    cfg.harnesses.antigravity_rules_path = "~/.gemini/GEMINI.md"
    cfg.harnesses.antigravity_rules_dir = str(ag_rules_dir)

    monkeypatch.setattr(Path, "expanduser", lambda self: Path(str(self).replace("~", str(tmp_path))))
    try:
        res = install_rules(cfg)
        chittam_rule = ag_rules_dir / "chittam.md"
        assert res["targets"]["antigravity"]["path"] == str(chittam_rule)
        rule_text = chittam_rule.read_text(encoding="utf-8")
        assert "trigger: model_decision" in rule_text
        assert "memory_search" in rule_text

        unres = uninstall_rules(cfg)
        assert unres["targets"]["antigravity"]["status"] == "removed"
        assert not chittam_rule.exists()
    finally:
        monkeypatch.undo()

    # install-cli symlink creation + doctor cli_path check
    bin_dir = tmp_path / "local_bin"
    fake_venv_bin = tmp_path / "venv_bin"
    fake_venv_bin.mkdir()
    for exe in ("chittam", "chittam-mcp"):
        p = fake_venv_bin / exe
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)
    fake_py = fake_venv_bin / "python"
    fake_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_py.chmod(0o755)

    monkeypatch.setattr("chittam.cli.sys.executable", str(fake_py))
    runner = CliRunner()
    cli_res = runner.invoke(cli_app, ["install-cli", "--bin-dir", str(bin_dir), "--json"])
    assert cli_res.exit_code == 0, cli_res.output
    payload = json.loads(cli_res.stdout)
    assert (bin_dir / "chittam").is_symlink()
    assert (bin_dir / "chittam-mcp").is_symlink()
    assert "chittam" in payload["linked"]

    monkeypatch.setenv("PATH", str(bin_dir))
    report = run_doctor(cfg, check_ollama=False)
    cli_chk = next(c for c in report["checks"] if c["name"] == "cli_path")
    assert cli_chk["status"] == "ok"


def test_bulk_prune_documents_with_null_fts_rowid(tmp_path: Path) -> None:
    import numpy as np

    cfg, _ = _isolated_cfg(tmp_path)
    with ChittamStore(cfg) as store:
        for i in range(30):
            doc = DocumentRecord(
                doc_id=f"doc:bulk:{i}",
                uri=f"/tmp/bulk/f{i}.md",
                source_harness="files",
                media_type=MediaType.MARKDOWN,
                project_id="bulk",
                canonical_tier=RepoTier.ACTIVE,
                title=f"f{i}.md",
                l0_summary=f"Bulk token_{i}",
                sha256=f"sha_{i}",
                updated_at="2026-11-29T00:00:00Z",
                chunks=[
                    ChunkRecord(
                        chunk_id=f"doc:bulk:{i}#c0",
                        doc_id=f"doc:bulk:{i}",
                        chunk_index=0,
                        contextual_header=f"[bulk | active | f{i}.md]",
                        content=f"BulkPruneToken_{i} unique payload",
                        token_estimate=6,
                    )
                ],
            )
            store.upsert_document(doc, _save_vec=False)
            vec = np.zeros(32, dtype=np.float32)
            vec[i % 32] = 1.0
            store.upsert_chunk_embeddings([f"doc:bulk:{i}#c0"], "test-model", vec.reshape(1, -1))

        # Simulate pre-v0.2.1 chunks without fts_rowid
        with store.conn:
            store.conn.execute("UPDATE chunks SET fts_rowid = NULL")

        keep = {f"doc:bulk:{i}" for i in range(5)}
        pruned = store.prune_documents(keep)
        assert pruned == 25

        st = store.get_stats()
        assert st["documents"] == 5
        assert st["chunks"] == 5
        assert st["embeddings"] == 5
        assert store.conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0] == 5

        assert store.search("BulkPruneToken_20") == []
        hits = store.search("BulkPruneToken_3")
        assert [h.doc_id for h in hits] == ["doc:bulk:3"]

