"""Owner-only evidence mutation; reader can distinguish current and history."""
import hashlib
from pathlib import Path
import pytest
from chittam.models import AppConfig, DocumentRecord, ChunkRecord, MediaType, RepoTier
from chittam.store import ChittamStore
from chittam.evidenced_decisions import record_evidenced_decision, decision_history
from chittam.scoped_mcp import _connect


def test_owner_correction_requires_same_project_current_version_evidence(tmp_path):
    cfg = AppConfig(data_dir=str(tmp_path/'data'))
    def doc(p, n, text):
        return DocumentRecord(doc_id=f'{p}:{n}', uri=f'{p}/{n}.md', source_harness='fixture', media_type=MediaType.MARKDOWN, project_id=p, canonical_tier=RepoTier.ACTIVE,title='source', l0_summary=text, sha256=hashlib.sha256(text.encode()).hexdigest(), updated_at='2026-01-01T00:00:00Z', chunks=[ChunkRecord(chunk_id=f'{p}:{n}:chunk',doc_id=f'{p}:{n}',chunk_index=0,content=text,contextual_header='fixture',token_estimate=10,project_id=p,canonical_tier=RepoTier.ACTIVE,uri=f'{p}/{n}.md',updated_at='2026-01-01T00:00:00Z')])
    def version(text): return hashlib.sha256(text.encode()).hexdigest()
    with ChittamStore(cfg) as store:
        for p,n,text in [('alpha','one','Old setting'),('alpha','two','New setting'),('beta','one','FOREIGN_CANARY')]: store.upsert_document(doc(p,n,text))
        old=record_evidenced_decision(store,project_id='alpha',topic='port',statement='old',evidence_chunk_id='alpha:one:chunk',evidence_sha256=version('Old setting'),expected_current_id=None)
        record_evidenced_decision(store,project_id='beta',topic='port',statement='FOREIGN_CANARY',evidence_chunk_id='beta:one:chunk',evidence_sha256=version('FOREIGN_CANARY'),expected_current_id=None)
        for bad in [dict(evidence_chunk_id='',evidence_sha256=''),dict(evidence_chunk_id='beta:one:chunk',evidence_sha256=version('FOREIGN_CANARY')),dict(evidence_chunk_id='alpha:two:chunk',evidence_sha256='0'*64),dict(evidence_chunk_id='alpha:two:chunk',evidence_sha256=version('New setting'),expected_current_id='wrong')]:
            args=dict(project_id='alpha',topic='port',statement='bad',expected_current_id=old.decision_id); args.update(bad)
            with pytest.raises(ValueError): record_evidenced_decision(store,**args)
        assert store.list_decisions('alpha')[0].decision_id==old.decision_id
        new=record_evidenced_decision(store,project_id='alpha',topic='port',statement='new',evidence_chunk_id='alpha:two:chunk',evidence_sha256=version('New setting'),expected_current_id=old.decision_id)
        conn=_connect(cfg.db_path)
        try:
            current=decision_history(conn,'alpha','port'); assert len(current)==1 and current[0]['decision_id']==new.decision_id and current[0]['state']=='current' and current[0]['evidence_status']=='version_match'
            history=decision_history(conn,'alpha','port',include_history=True); assert [r['state'] for r in history]==['current','historical'] and history[1]['superseded_by']==new.decision_id and history[1]['evidence']['uri']=='alpha/one.md' and 'FOREIGN_CANARY' not in str(history)
            store.delete_document('alpha:two')
            assert decision_history(conn,'alpha','port')[0]['evidence_status']=='unavailable_or_changed'
        finally: conn.close()
