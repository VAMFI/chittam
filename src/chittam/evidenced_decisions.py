"""Optional owner-only evidence-linked correction for the existing decision ledger."""
from __future__ import annotations

import hashlib
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from chittam.config import redact_secrets
from chittam.models import DecisionRecord
from chittam.store import ChittamStore


def _source(conn: sqlite3.Connection, project: str, chunk_id: str) -> sqlite3.Row | None:
    return conn.execute("""SELECT c.content,d.uri,d.updated_at FROM chunks c JOIN documents d ON d.doc_id=c.doc_id
        WHERE c.chunk_id=? AND d.project_id COLLATE BINARY=?""", (chunk_id,project)).fetchone()


def record_evidenced_decision(store: ChittamStore, *, project_id: str, topic: str, statement: str,
                              evidence_chunk_id: str, evidence_sha256: str,
                              expected_current_id: str | None) -> DecisionRecord:
    """Trusted owner operation, NOT a tool. Compare-and-set current version and exact scoped evidence."""
    if (not project_id or project_id.strip()!=project_id or not topic.strip() or len(topic)>200
            or not statement.strip() or len(statement)>2048 or not evidence_chunk_id):
        raise ValueError("Missing or invalid decision/evidence")
    topic=topic.strip()
    # BEGIN IMMEDIATE serializes the current-version and evidence checks with writes.
    with store._lock, store.conn:
        conn=store.conn
        conn.execute("BEGIN IMMEDIATE")
        evidence=_source(conn,project_id,evidence_chunk_id)
        if evidence is None or hashlib.sha256(evidence['content'].encode()).hexdigest()!=evidence_sha256:
            raise ValueError("Evidence unavailable, foreign, or changed")
        active=conn.execute("""SELECT decision_id FROM decisions WHERE project_id COLLATE BINARY=?
            AND LOWER(topic)=LOWER(?) AND valid_to IS NULL""",(project_id,topic)).fetchall()
        if len(active)>1 or (active[0]['decision_id'] if active else None)!=expected_current_id:
            raise ValueError("Current decision changed or ambiguous")
        # Optional table is created only by explicitly authorized owner operation.
        conn.execute("""CREATE TABLE IF NOT EXISTS decision_evidence (
            decision_id TEXT PRIMARY KEY REFERENCES decisions(decision_id) ON DELETE CASCADE,
            chunk_id TEXT NOT NULL, content_sha256 TEXT NOT NULL, uri TEXT NOT NULL, source_updated_at TEXT NOT NULL)""")
        now=datetime.now(timezone.utc).isoformat()
        record=DecisionRecord(decision_id=f"dec_{uuid.uuid4().hex[:12]}",project_id=project_id,topic=topic,
                              statement=redact_secrets(statement),source_harness='owner_evidence',
                              valid_from=now,created_at=now)
        if expected_current_id:
            conn.execute("UPDATE decisions SET valid_to=?,superseded_by=? WHERE decision_id=?",
                         (now,record.decision_id,expected_current_id))
        conn.execute("""INSERT INTO decisions(decision_id,project_id,topic,statement,source_harness,valid_from,valid_to,superseded_by,created_at)
            VALUES (?,?,?,?,?,?,NULL,NULL,?)""",(record.decision_id,project_id,topic,record.statement,
            record.source_harness,now,now))
        conn.execute("INSERT INTO decision_evidence VALUES (?,?,?,?,?)",(record.decision_id,evidence_chunk_id,
            evidence_sha256,evidence['uri'],evidence['updated_at']))
        return record


def decision_history(conn: sqlite3.Connection, project: str, topic: str, *, include_history: bool=False) -> list[dict[str, Any]]:
    """Exact project only, compact current decision by default; history explicitly requested."""
    if not topic.strip() or len(topic)>200:
        return []
    has_evidence=conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_evidence'").fetchone() is not None
    # Query contains fixed SQL only; callers cannot supply a project via the scoped MCP tool.
    evidence_fields=", e.chunk_id,e.content_sha256,e.uri,e.source_updated_at" if has_evidence else ""
    join=" LEFT JOIN decision_evidence e ON e.decision_id=d.decision_id" if has_evidence else ""
    current_filter="" if include_history else " AND d.valid_to IS NULL"
    rows=conn.execute(f"""SELECT d.decision_id,d.project_id,d.topic,d.statement,d.valid_from,d.valid_to,
        (SELECT successor.decision_id FROM decisions successor WHERE successor.decision_id=d.superseded_by
        AND successor.project_id COLLATE BINARY=d.project_id) AS superseded_by {evidence_fields}
        FROM decisions d {join} WHERE d.project_id COLLATE BINARY=? AND LOWER(d.topic)=LOWER(?) {current_filter}
        ORDER BY (d.valid_to IS NOT NULL),d.created_at DESC,d.rowid DESC LIMIT 10""",(project,topic.strip())).fetchall()
    output=[]
    for row in rows:
        item={k: redact_secrets(row[k]) if isinstance(row[k],str) else row[k]
              for k in ('decision_id','project_id','topic','statement','valid_from','valid_to','superseded_by')}
        item['statement']=item['statement'][:2048]
        item['state']='historical' if row['valid_to'] else 'current'
        item['evidence_status']='unlinked_legacy'
        if has_evidence and row['chunk_id']:
            source=_source(conn,project,row['chunk_id'])
            if source is not None and source['uri']==row['uri'] and hashlib.sha256(source['content'].encode()).hexdigest()==row['content_sha256']:
                item['evidence_status']='version_match'
                item['evidence']={'chunk_id':row['chunk_id'],'sha256':row['content_sha256'],
                                  'uri':redact_secrets(row['uri']),'source_updated_at':row['source_updated_at']}
            else:
                item['evidence_status']='unavailable_or_changed'
        output.append(item)
    return output
