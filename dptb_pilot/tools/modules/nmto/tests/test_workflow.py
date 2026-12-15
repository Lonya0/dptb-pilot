import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from dptb_pilot.tools.modules import nmto
from dptb_pilot.tools.modules.nmto import periodic, common, worker


@pytest.mark.parametrize('version', ['1.0','1.1'])
def test_real_kmat_layout_and_reader(kmat, version):
    file = kmat(version)
    info = nmto.nmto_validate_kmat(file, for_transport=True)['header']
    assert info['version'] == 'KMATv' + version
    assert info['hermiticity_error'] == 0.
    from dptb_pilot.tools.modules.nmto.engines.nmto_kmat import read_kmat
    data = read_kmat(file)
    np.testing.assert_allclose(data.H_of_E(0,0,0), [[-2.]])


@pytest.mark.parametrize('corruption', ['truncate','extra','magic','nenu','nan','record','grid'])
def test_reject_corrupt_kmat(kmat, corruption):
    file = kmat(nan=corruption=='nan')
    raw = bytearray(file.read_bytes())
    if corruption=='truncate': raw=raw[:-16]
    if corruption=='extra': raw.extend(b'extra')
    if corruption=='magic': raw[:8]=b'badmagic'
    if corruption=='nenu': raw[28:32]=struct.pack('<i', 2**30)
    if corruption=='record': raw[260:264]=struct.pack('<i', 999)
    if corruption=='grid': raw[36:40]=struct.pack('<i', 6)
    file.write_bytes(raw)
    with pytest.raises(ValueError): nmto.nmto_validate_kmat(file, for_transport=True)


def test_clean_wire_actual_reference_numerics(kmat, tmp_path):
    file = kmat()
    result = nmto.nmto_run_negf(file, [.3, .8], work_path=str(tmp_path))
    values = np.loadtxt(result['transmission_file'], ndmin=2)
    np.testing.assert_allclose(values[:,1], 1., atol=1e-7)
    assert max(values[:,2]) < 1e-6
    assert np.all(values[:,3] == 1)
    assert np.all(values[:,4] >= 0)
    with np.load(result['scattering_file']) as data:
        assert data['S_0'].shape == (2,2)


def test_energy_extrapolation_rejected_before_output(kmat, tmp_path):
    with pytest.raises(ValueError, match='coverage'):
        nmto.nmto_run_negf(kmat(), [100.], work_path=str(tmp_path))
    assert not (tmp_path/'nmto_negf').exists()


def fake_scf(monkeypatch, tmp_path, texts, codes=None):
    (tmp_path/'CTRL').write_text('IO OUTPUT=out ERR=err\n')
    calls=[]
    def run(argv, cwd, label, timeout, **kwargs):
        i=len(calls);calls.append(argv)
        log=cwd/f'log{i}.txt';log.write_text('')
        (cwd/'out').write_text(texts[min(i,len(texts)-1)])
        return {'returncode': (codes or [0]*len(texts))[min(i,len(texts)-1)],'log_path':log,'command':argv}
    monkeypatch.setattr(periodic,'run',run)
    return calls


def test_scf_restarts_and_reads_ctrl_output(monkeypatch,tmp_path):
    calls=fake_scf(monkeypatch,tmp_path,['GETQ: IDXDN was changed -> RESTART nm command','Jolly good show!'],[1,0])
    result=nmto.nmto_run_scf(tmp_path)
    assert result['converged'] and len(calls)==2
    assert list((tmp_path/'.nmto-history').rglob('*-out'))
    (tmp_path/'out').write_text('Later postprocessing replaced native OUTPUT')
    assert 'Jolly good show!' in result['convergence_log'].read_text()


def test_scf_does_not_accept_old_or_missing_convergence(monkeypatch,tmp_path):
    fake_scf(monkeypatch,tmp_path,['maximum iterations'])
    (tmp_path/'out').write_text('Jolly good show!')
    with pytest.raises(RuntimeError,match='did not converge'):
        nmto.nmto_run_scf(tmp_path)
    assert not json.loads((tmp_path/'nmto-scf.json').read_text())['converged']


def test_scf_restart_limit(monkeypatch,tmp_path):
    calls=fake_scf(monkeypatch,tmp_path,['RESTART nm command'])
    with pytest.raises(RuntimeError,match='limit'):
        nmto.nmto_run_scf(tmp_path,max_restarts=2)
    assert len(calls)==2


def test_ctrl_cannot_redirect_logs_outside_case(monkeypatch,tmp_path):
    (tmp_path/'CTRL').write_text('OUTPUT=../important ERR=err')
    with pytest.raises(ValueError,match='inside'):
        nmto.nmto_run_scf(tmp_path)


def test_export_fresh_kmat_and_restore_switch(monkeypatch,tmp_path,kmat):
    data=kmat(name='input_kmat').read_bytes()
    (tmp_path/'CTRL').write_text('RDOH=F DRS=F')
    (tmp_path/'nmto-scf.json').write_text('{"converged":true}')
    (tmp_path/'KMAT').write_text('old')
    def run(*args,**kwargs):
        assert (tmp_path/'z-dumphk').exists()
        assert not (tmp_path/'KMAT').exists()
        (tmp_path/'KMAT').write_bytes(data)
        return {'returncode':0}
    monkeypatch.setattr(periodic,'run',run)
    assert nmto.nmto_export_kmat(tmp_path)['header']['version']=='KMATv1.1'
    assert not (tmp_path/'z-dumphk').exists()


def test_export_does_not_reuse_stale_result(monkeypatch,tmp_path):
    (tmp_path/'CTRL').write_text('RDOH=F')
    (tmp_path/'nmto-scf.json').write_text('{"converged":true}')
    (tmp_path/'KMAT').write_text('old')
    monkeypatch.setattr(periodic,'run',lambda *a,**k:{'returncode':0})
    with pytest.raises(FileNotFoundError):nmto.nmto_export_kmat(tmp_path)


def test_workdir_lock_rejects_concurrent_use(tmp_path):
    with common.lock(tmp_path):
        with pytest.raises(RuntimeError,match='locked'):
            with common.lock(tmp_path):pass
    assert not (tmp_path/'.nmto-pilot.lock').exists()


def test_process_failure_and_timeout_leave_log(tmp_path):
    with pytest.raises(RuntimeError,match='exited'):
        common.run([sys.executable,'-c','raise SystemExit(2)'],tmp_path,'fail',10)
    with pytest.raises(TimeoutError):
        common.run([sys.executable,'-c','import time; time.sleep(10)'],tmp_path,'timeout',1)
    assert len(list(tmp_path.glob('*.log')))==2


def test_frozen_actual_formula_and_split(transport,tmp_path):
    result=nmto.nmto_run_supercurrent(tmp_path,transport,model='frozen',work_path=str(tmp_path))
    data=np.loadtxt(result['cpr_file'])
    expected=.25*.5*np.sin(data[:,0])/np.sqrt(1-.5*np.sin(data[:,0]/2)**2)
    np.testing.assert_allclose(data[:,1],expected,atol=1e-14)
    summary=json.loads(result['report_path'].read_text())
    assert summary['included_weight']==1 and not summary['partial']
    split=nmto.nmto_split_cpr(result['cpr_file'],work_path=str(tmp_path))
    assert np.loadtxt(split['output_files']['frozen']).shape==(65,3)


def test_partial_result_is_not_full_completion(transport,tmp_path):
    result=nmto.nmto_run_supercurrent(tmp_path,transport,model='frozen',limit=1,work_path=str(tmp_path))
    assert result['status']=='partial'


@pytest.mark.parametrize('kind',['weights','partner','not_converged','different_T','bad_key'])
def test_reject_bad_dataset(transport,kind):
    file=transport/'adaptive/DATASET.json';d=json.loads(file.read_text())
    if kind=='weights': d['records'][0]['weight']=2.
    if kind=='partner': d['records'][0]['partner_index']=8
    if kind=='not_converged': d['converged']=False
    if kind=='different_T': d['records'][0]['T']=.3
    if kind=='bad_key': d['records'][0]['key']='../../outside'
    file.write_text(json.dumps(d))
    with pytest.raises(ValueError):worker.read_dataset(transport,False)


def test_reference_surface_green_matches_analytic():
    from dptb_pilot.tools.modules.nmto.engines.green import lead_surface
    z=.3+.1j
    actual,_=lead_surface(z,np.array([[0.]]),np.eye(1),np.array([[-1.]]),np.zeros((1,1)),'left')
    expected=(z-np.sqrt(z*z-4))/2
    assert abs(actual[0,0]-expected)<1e-11


def test_full_and_first_order_continuation_agree_for_linear_pencil(monkeypatch):
    from dptb_pilot.tools.modules.nmto.engines import supercurrent as engine
    q=np.array([[.2]]);s=np.array([[1.]])
    points=[q-e*s for e in engine.ENERGIES_RY]
    monkeypatch.setattr(engine,'MODEL','full')
    full=engine.make_Qfunc(q,s,points)(1e-5)
    monkeypatch.setattr(engine,'MODEL','firstorder')
    first=engine.make_Qfunc(q,s,points)(1e-5)
    np.testing.assert_allclose(full,first,atol=1e-14)


def test_zero_gap_has_zero_anomalous_current():
    from dptb_pilot.tools.modules.nmto.engines import supercurrent as engine
    lead=SimpleNamespace(k0=np.zeros((1,1)),density0=np.eye(1),kp=np.array([[-1.]]),densityp=np.zeros((1,1)))
    q=np.array([[0.,-.2],[-.2,0.]],complex)-.01j*np.eye(2)
    value=engine.full_derivatives_lowrank(q,q.conj().T,lead,lead,.01,0.)
    np.testing.assert_allclose(value,0.,atol=1e-14)


def test_lowrank_current_matches_direct_nambu_inverse():
    from dptb_pilot.tools.modules.nmto.engines import supercurrent as engine
    from dptb_pilot.tools.modules.nmto.engines.exact_bcs_embedding import current_derivatives_integrand
    lead=SimpleNamespace(k0=np.zeros((1,1)),density0=np.eye(1),kp=np.array([[-1.]]),densityp=np.zeros((1,1)))
    h=np.array([[.1,-.2],[-.2,-.1]],complex);s=np.eye(2)
    for omega in [.001,.01,.1]:
        q=h-1j*omega*s
        actual=engine.full_derivatives_lowrank(q,q.conj().T,lead,lead,omega,.02)
        expected=current_derivatives_integrand(h,s,lead,lead,omega,.02)
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-10)


def test_pipeline_preflight_and_failure_checkpoint(tmp_path):
    config=tmp_path/'nmto.json'
    config.write_text(json.dumps({'steps':[{'id':'first','tool':'nmto_validate_inputs','arguments':{'nmto_root':'.'}},
                                         {'id':'next','tool':'nmto_split_cpr','arguments':{'input_file':'missing'}}]}))
    with pytest.raises(RuntimeError,match='first'):nmto.nmto_run_pipeline(tmp_path)
    state=json.loads((tmp_path/'nmto-pipeline.json').read_text())
    assert state['status']=='failed' and len(state['steps'])==1
    config.write_text(json.dumps({'steps':[{'id':'bad','tool':'nmto_run_pipeline','arguments':{'workspace':'.'}}]}))
    with pytest.raises(ValueError,match='recursive'):nmto.nmto_run_pipeline(tmp_path)
