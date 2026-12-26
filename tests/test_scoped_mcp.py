"""Actual stdio protocol with an isolated owner-created Chittam index."""
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import yaml

from chittam.atlas import save_atlas
from chittam.models import AppConfig, CanonicalRepo, DocumentRecord, ChunkRecord, MediaType, RepoTier
from chittam.store import ChittamStore


def test_scoped_stdio(tmp_path):
    cfg=AppConfig(data_dir=str(tmp_path/'data'), config_dir=str(tmp_path/'config'))
    cfg.atlas_path.parent.mkdir()
    save_atlas({p:CanonicalRepo(project_id=p,name=p,family='shared',path=str(tmp_path/p)) for p in ('alpha','beta')},cfg.atlas_path)
    conf=tmp_path/'config.yaml'
    conf.write_text(yaml.safe_dump(cfg.model_dump(mode='json')))
    def doc(p, text):
        return DocumentRecord(doc_id=f'{p}:doc',uri=f'{p}/source.md',source_harness='synthetic',media_type=MediaType.MARKDOWN,project_id=p,canonical_tier=RepoTier.ACTIVE,title=f'{p} title',l0_summary=text,sha256='synthetic-'+p,updated_at='2026-01-01T00:00:00Z',chunks=[ChunkRecord(chunk_id=f'{p}:chunk',doc_id=f'{p}:doc',chunk_index=0,content=text,contextual_header='fixture',token_estimate=10,project_id=p,canonical_tier=RepoTier.ACTIVE,uri=f'{p}/source.md',updated_at='2026-01-01T00:00:00Z')])
    with ChittamStore(cfg) as store:
        store.upsert_document(doc('alpha','sharedtopic alphacanary'))
        store.upsert_document(doc('beta','sharedtopic betacanary'))
        store.record_decision('alpha','topic','ALPHA_DECISION')
        store.record_decision('beta','topic','BETA_DECISION')
    before=cfg.db_path.read_bytes()
    env={'HOME':str(tmp_path),'CHITTAM_CONFIG':str(conf),'CHITTAM_SCOPED_PROJECT':'alpha','PYTHONPATH':str(Path(__file__).resolve().parents[1]/'src'),'PYTHONDONTWRITEBYTECODE':'1'}
    params=StdioServerParameters(command=sys.executable,args=['-m','chittam.scoped_mcp'],env=env)
    def error(r):
        return getattr(r,"is_error",getattr(r,"isError",False))
    def result(r):
        assert not error(r)
        return getattr(r,"structured_content",getattr(r,"structuredContent",None)) or json.loads(r.content[0].text)
    async def run():
        async with stdio_client(params) as (r,w):
            async with ClientSession(r,w) as session:
                await session.initialize()
                tools=await session.list_tools()
                assert {t.name for t in tools.tools}=={'memory_search','memory_get_chunk','decision_recall'}
                assert not (await session.list_resources()).resources
                assert not (await session.list_prompts()).prompts
                res=result(await session.call_tool('memory_search',{'query':'sharedtopic'})); assert len(res['results'])==1
                assert res['results'][0]['chunk_id']=='alpha:chunk' and 'betacanary' not in json.dumps(res)
                res=result(await session.call_tool('memory_get_chunk',{'chunk_id':'alpha:chunk'}));assert res['found'] and 'alphacanary' in res['content']
                foreign=result(await session.call_tool('memory_get_chunk',{'chunk_id':'beta:chunk'}));unknown=result(await session.call_tool('memory_get_chunk',{'chunk_id':'unknown'}));assert foreign==unknown=={'found':False}
                override=await session.call_tool('memory_search',{'query':'sharedtopic','project_id':'beta'})
                assert error(override) or 'betacanary' not in json.dumps(result(override))
                specific=result(await session.call_tool('memory_search',{'query':'betacanary'}));assert specific['results']==[]
                decision=result(await session.call_tool('decision_recall',{'topic':'topic'}));assert len(decision['decisions'])==1 and decision['decisions'][0]['evidence_status']=='unlinked_legacy' and 'BETA_DECISION' not in json.dumps(decision)
                assert error(await session.call_tool('record_decision',{'project_id':'alpha','topic':'bad','statement':'bad'}))
    asyncio.run(run())
    assert cfg.db_path.read_bytes()==before
    for bad in ('', 'missing','shared','ALPHA','*'):
        failing=subprocess.run([sys.executable,'-m','chittam.scoped_mcp'],env={**env,'CHITTAM_SCOPED_PROJECT':bad},capture_output=True,input=b'',timeout=10)
        assert failing.returncode!=0 and failing.stdout==b''
