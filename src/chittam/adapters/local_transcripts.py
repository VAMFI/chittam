"""Opt-in local transcript files with explicit canonical project ownership."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

from chittam.adapters import (
    chunk_markdown_or_text, make_doc_id, make_l0_summary,
    normalize_iso_timestamp, sha256_text,
)
from chittam.atlas import match_repo_for_path
from chittam.config import is_path_excluded, redact_secrets
from chittam.models import AppConfig, CanonicalRepo, DocumentRecord, LocalTranscriptSource, MediaType


def _safe_path(path: Path, cfg: AppConfig, *, directory: bool = False) -> bool:
    # Reject symlinks anywhere in the supplied path, including intermediate directories.
    if not path.is_absolute() or ".." in path.parts:
        return False
    try:
        if any(p.is_symlink() for p in (path, *path.parents)):
            return False
        return not is_path_excluded(path, cfg.privacy, is_dir=directory)[0]
    except (OSError, ValueError):
        return False


def explicit_transcript_paths(cfg: AppConfig) -> set[Path]:
    """Files reserved for typed import only, including its ownership sidecar."""
    paths = set()
    for source in cfg.local_transcripts:
        path = Path(source.path)
        paths.add(path)
        if source.harness == "freehand":
            paths.add(path.parent / "session.json")
    return paths


def normalized_path(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def generic_exclusion_roots(cfg: AppConfig) -> tuple[Path, ...]:
    """Independent, persistent generic-only exclusions; never grant typed access."""
    roots = set()
    for raw in cfg.generic_scan_exclude_paths:
        path = Path(raw).expanduser()
        if not path.is_absolute() or ".." in path.parts:
            raise ValueError("generic_scan_exclude_paths requires absolute paths without '..'")
        roots.update((path, normalized_path(path)))
    return tuple(roots)


def path_is_excluded(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path == root or root in path.parents for root in roots)


def protected_transcript_scope(source: LocalTranscriptSource) -> Path:
    path = normalized_path(Path(source.path))
    return path.parent if source.harness == "freehand" else path


def overlapping_transcript_has_boundary(source: LocalTranscriptSource, cfg: AppConfig) -> bool:
    scope = protected_transcript_scope(source)
    exclusions = generic_exclusion_roots(cfg)
    if path_is_excluded(scope, exclusions):
        return True
    for raw in cfg.privacy.scan_roots:
        scan = normalized_path(Path(raw))
        if scan == scope or scan in scope.parents or scope in scan.parents:
            return False
    return True


def reserved_transcript_path(path: Path, cfg: AppConfig) -> bool:
    # FreeHand's session directory may contain journals/backups. None are
    # authorized merely because the transcript was explicitly selected.
    return path in explicit_transcript_paths(cfg) or any(
        source.harness == "freehand" and Path(source.path).parent in path.parents
        for source in cfg.local_transcripts
    )


def _read(path: Path, cfg: AppConfig) -> tuple[str, float] | None:
    if not _safe_path(path, cfg):
        return None
    try:
        # Walk using directory descriptors so a swapped parent symlink cannot
        # redirect the read after the policy check.
        parent = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in path.parts[1:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                os.close(parent)
                parent = child
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        finally:
            os.close(parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            limit = cfg.privacy.max_text_file_bytes
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                return None
            data = stream.read(limit + 1)
            if len(data) > limit or os.fstat(stream.fileno()).st_nlink != 1:
                return None
        return data.decode("utf-8"), info.st_mtime
    except (OSError, UnicodeError, ValueError):
        return None


def _text(content: Any, allowed: set[str], *, plain: bool = False) -> str:
    if plain and isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(
        item["text"].strip() for item in content
        if isinstance(item, dict) and item.get("type") in allowed
        and isinstance(item.get("text"), str) and item["text"].strip()
    )


def _parse(source: LocalTranscriptSource, cfg: AppConfig):
    path = Path(source.path)
    if source.harness == "freehand":
        if path.name != "transcript.json":
            return None
    elif path.suffix != ".jsonl":
        return None
    read = _read(path, cfg)
    if read is None:
        return None
    raw, mtime = read
    try:
        if source.harness == "freehand":
            session_read = _read(path.parent / "session.json", cfg)
            if session_read is None:
                return None
            session = json.loads(session_read[0])
            items = json.loads(raw)
            if not isinstance(session, dict) or not isinstance(items, dict):
                return None
            if not isinstance(session.get("id"), str) or not isinstance(items.get("items"), list):
                return None
            cwd = session.get("cwd")
            timestamp = session.get("created")
            turns = []
            for ordinal, item in enumerate(items["items"], 1):
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                role = item.get("role")
                if role in ("user", "assistant"):
                    allowed = {"text", "input_text"} if role == "user" else {"text", "output_text"}
                    turns.append((ordinal, role, _text(item.get("content"), allowed, plain=True), item.get("timestamp")))
            return cwd, timestamp, turns, "item", mtime
        rows = []
        for line in raw.splitlines():
            rows.append(json.loads(line) if line.strip() else None)
        if not rows or not isinstance(rows[0], dict):
            return None
        header = rows[0]
        if source.harness == "pi":
            if header.get("type") != "session" or not isinstance(header.get("id"), str):
                return None
            cwd, timestamp = header.get("cwd"), header.get("timestamp")
        else:
            payload = header.get("payload")
            if header.get("type") != "session_meta" or not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
                return None
            cwd, timestamp = payload.get("cwd"), header.get("timestamp")
        turns = []
        for ordinal, row in enumerate(rows[1:], 2):
            if not isinstance(row, dict):
                continue
            if row.get("type") in ("session", "session_meta"):
                return None
            if source.harness == "pi" and row.get("type") == "message":
                msg = row.get("message")
                if isinstance(msg, dict) and msg.get("role") in ("user", "assistant"):
                    turns.append((ordinal, msg["role"], _text(msg.get("content"), {"text"}, plain=True), row.get("timestamp")))
            elif source.harness == "codex" and row.get("type") == "response_item":
                msg = row.get("payload")
                if isinstance(msg, dict) and msg.get("type") == "message" and msg.get("role") in ("user", "assistant"):
                    allowed = {"input_text"} if msg["role"] == "user" else {"output_text"}
                    turns.append((ordinal, msg["role"], _text(msg.get("content"), allowed), row.get("timestamp")))
        return cwd, timestamp, turns, "line", mtime
    except (ValueError, TypeError, RecursionError):
        return None


def load_local_transcripts(cfg: AppConfig, atlas: dict[str, CanonicalRepo]) -> list[DocumentRecord]:
    """Import only explicitly bound files. Unknown or mismatched ownership is rejected."""
    if MediaType.TRANSCRIPT not in cfg.privacy.enabled_media:
        return []
    docs: dict[str, DocumentRecord] = {}
    for source in cfg.local_transcripts:
        if not overlapping_transcript_has_boundary(source, cfg):
            continue
        parsed = _parse(source, cfg)
        if parsed is None:
            continue
        cwd, timestamp, turns, locator, mtime = parsed
        if not isinstance(cwd, str) or not _safe_path(Path(cwd), cfg, directory=True):
            continue
        repo = match_repo_for_path(cwd, atlas)
        if repo is None or repo.project_id != source.project_id:
            continue
        root = Path(repo.path)
        if not _safe_path(root, cfg, directory=True) or not root.is_dir() or not Path(cwd).is_dir():
            continue
        # An unregistered nested repository or conflicting canonical aliases
        # cannot inherit a parent's attribution. Never guess from text.
        if sum(Path(r.path) == root for r in atlas.values()) != 1:
            continue
        if any((parent / ".git").exists()
               for parent in (Path(cwd), *Path(cwd).parents)
               if parent != root and root in parent.parents):
            continue
        for ordinal, role, text, turn_time in turns:
            text = redact_secrets(text).strip()
            if not text:
                continue
            uri = f"{source.path}#{locator}={ordinal}"
            doc_id = make_doc_id(f"{source.harness}_local", uri)
            updated = normalize_iso_timestamp(
                turn_time if isinstance(turn_time, (str, int, float)) else
                timestamp if isinstance(timestamp, (str, int, float)) else None,
                fallback_mtime=mtime,
            )
            body = f"{role}: {text}"
            chunks = chunk_markdown_or_text(doc_id, body, repo.project_id, repo.tier, uri, updated)
            chunks = chunks[:cfg.privacy.max_chunks_per_doc]
            if chunks:
                docs[doc_id] = DocumentRecord(
                    doc_id=doc_id, uri=uri, source_harness=source.harness,
                    media_type=MediaType.TRANSCRIPT, project_id=repo.project_id,
                    canonical_tier=repo.tier, title=f"{source.harness} {role} {ordinal}",
                    l0_summary=make_l0_summary(text), sha256=sha256_text(body + "\n" + updated),
                    updated_at=updated, chunks=chunks,
                    metadata={"record_ordinal": ordinal, "locator": locator, "role": role},
                )
    return list(docs.values())
