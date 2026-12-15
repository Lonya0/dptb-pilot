"""Both real plugin protocol boundaries, using deterministic scientific fixtures."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from dptb_pilot.tools.modules.nmto import TOOLS, READ_ONLY_TOOLS
from runtime.registry import ToolRegistry
import runtime

REPO=Path(__file__).resolve().parents[5]
PLUGIN=Path(runtime.__file__).resolve().parent.parent


@pytest.mark.parametrize('name',sorted(TOOLS))
def test_all_tools_schema_metadata_and_lazy_loading(name):
    spec=ToolRegistry().get(name)
    assert spec.function is TOOLS[name]
    assert spec.category=='nmto' and spec.remote_capable
    assert spec.read_only == (name in READ_ONLY_TOOLS)
    assert spec.requires_confirmation == (name not in READ_ONLY_TOOLS)
    assert not spec.parallel_safe
    assert spec.schema()['additionalProperties'] is False


def call(backend, tmp_path, name, arguments, approved=True):
    env={**os.environ,'DPTB_PILOT_WORKSPACE':str(tmp_path),'DPTB_PILOT_REPO_ROOT':str(REPO),
         'PYTHONPATH':os.pathsep.join([str(PLUGIN),str(REPO)]),'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'}
    env.pop('DPTB_PILOT_CONFIG',None)
    if backend=='codex':
        command=[sys.executable,'-m','runtime','--session-id','nmto-test','tool','call',name,
                 '--input-json',json.dumps(arguments)]
        if approved:command.append('--confirmed')
        result=subprocess.run(command,cwd=tmp_path,env=env,capture_output=True,text=True,encoding='utf-8',timeout=60)
        return json.loads(result.stdout)
    request=dict(version=1,workspace=str(tmp_path),host_id='nmto-test',session_id='nmto-test',
                 operation='tool.call',approved=approved,params=dict(name=name,arguments=arguments))
    result=subprocess.run([sys.executable,'-m','runtime.dsh'],input=json.dumps(request),cwd=tmp_path,env=env,
                          capture_output=True,text=True,encoding='utf-8',timeout=60)
    payload=json.loads(result.stdout)
    return payload['data'] if payload['ok'] else payload


@pytest.mark.parametrize('backend',['codex','dsh'])
def test_real_protocol_kmat_call_and_validation(backend,tmp_path,kmat):
    file=kmat()
    response=call(backend,tmp_path,'nmto_validate_kmat',dict(kmat_file=str(file),for_transport=True),False)
    assert response['ok'],response
    assert response['data']['status']=='succeeded',response
    assert response['data']['result']['header']['version']=='KMATv1.1'
    rejected=call(backend,tmp_path,'nmto_validate_kmat',dict(kmat_file=str(file),made_up=True),False)
    assert not rejected['ok'] or rejected['data']['status']=='failed'


@pytest.mark.parametrize('backend',['codex','dsh'])
def test_real_protocol_approval_and_scientific_artifacts(backend,tmp_path,kmat):
    file=kmat()
    arguments=dict(kmat_file=str(file),energies_ry=[.4],work_path=str(tmp_path),output_dir_name='results')
    blocked=call(backend,tmp_path,'nmto_run_negf',arguments,False)
    assert not blocked['ok']
    response=call(backend,tmp_path,'nmto_run_negf',arguments,True)
    assert response['ok'],response
    assert response['data']['status']=='succeeded',response
    result=response['data']['result']
    assert Path(result['transmission_file']).is_file()
    assert response['artifacts'],response


@pytest.mark.parametrize('backend',['codex','dsh'])
def test_real_protocol_frozen_and_split_pipeline(backend,tmp_path,transport):
    config={'steps':[
        {'id':'cpr','tool':'nmto_run_supercurrent','arguments':{'sns_root':'.','transport_dir':'transport',
         'model':'frozen','work_path':'.','output_dir_name':'cpr'}},
        {'id':'split','tool':'nmto_split_cpr','arguments':{'input_file':'cpr/cpr.dat',
         'work_path':'.','output_dir_name':'split'}}]}
    (tmp_path/'nmto.json').write_text(json.dumps(config))
    response=call(backend,tmp_path,'nmto_run_pipeline',{'workspace':str(tmp_path)},True)
    assert response['ok'],response
    assert response['data']['status']=='succeeded',response
    assert (tmp_path/'split/cpr_frozen.dat').is_file()
    assert json.loads((tmp_path/'nmto-pipeline.json').read_text())['status']=='succeeded'


def test_dsh_nmto_remote_queue_preserves_typed_workspace(monkeypatch,tmp_path):
    from runtime import dsh, cli
    from runtime.config import save_config
    from runtime.state import StateStore
    from runtime.executors.remote import RemoteExecutor

    monkeypatch.setenv('DPTB_PILOT_WORKSPACE',str(tmp_path))
    monkeypatch.delenv('DPTB_PILOT_CONFIG',raising=False)
    monkeypatch.setattr(cli,'_ensure_runner',lambda *a:{'running':True})
    save_config({'profiles':{'nmto-cpu':{'type':'slurm','hostname':'fixture','username':'fixture'}}})
    req=dict(version=1,host_id='nmto',session_id='remote',approved=True,request_id='nmto-submit-1')
    async def scenario():
        await dsh.dispatch({**req,'operation':'continuation.begin','params':{'goal':'NMTO test goal'}})
        task=await dsh.dispatch({**req,'operation':'task.submit','params':{
            'name':'nmto_run_pipeline','arguments':{'workspace':str(tmp_path)},'profile':'nmto-cpu'}})
        assert task['status']=='queued'
        calls=[]
        async def submit(_self,profile_id,profile,name,args,directory):
            calls.append((name,args))
            return {'remote_task_id':'fixture-id'}
        monkeypatch.setattr(RemoteExecutor,'submit',submit)
        store=StateStore(session_id=dsh.session_key('nmto','remote'))
        await dsh.submit_queued(store)
        assert calls==[('nmto_run_pipeline',{'workspace':str(tmp_path)})]
        assert store.load('tasks',task['state_id'])['status']=='submitted'
    asyncio.run(scenario())
