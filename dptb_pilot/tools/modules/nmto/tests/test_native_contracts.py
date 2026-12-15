"""Native stages tested against process/output contracts, without claiming a native run."""
import json
import os
from pathlib import Path

import pytest

from dptb_pilot.tools.modules import nmto
from dptb_pilot.tools.modules.nmto import periodic, sns


def test_empty_sphere_sequence_reinitializes_basis(monkeypatch,tmp_path):
    (tmp_path/'CTRL').write_text('IO OUTPUT=out ERR=err')
    calls=[]
    def run(argv,cwd,label,timeout,**kwargs):
        calls.append(argv[-1]); log=cwd/f'{len(calls)}.log'; log.write_text('Jolly good show!')
        return {'log_path':log,'returncode':0}
    monkeypatch.setattr(periodic,'run',run)
    nmto.nmto_run_scf(tmp_path,initialize=True,empty_spheres=True)
    assert calls==['lmctl','lmes','lmctl','lmhart','nm']


def test_postprocess_requires_fresh_output_and_passes_interactive_input(monkeypatch,tmp_path):
    (tmp_path/'CTRL').write_text('test')
    (tmp_path/'BNDS.DAT').write_text('old')
    def run(argv,cwd,label,timeout,**kwargs):
        assert argv==['gnubnd.run']
        assert kwargs['stdin']=='title\nt\n'
        assert not (cwd/'BNDS.DAT').exists()
        (cwd/'BNDS.DAT').write_text('new')
        return {'returncode':0}
    monkeypatch.setattr(periodic,'run',run)
    result=nmto.nmto_run_postprocess(tmp_path,'gnubnd',['BNDS.DAT'],stdin_text='title\nt\n')
    assert result['output_files'][0].read_text()=='new'


def test_build_uses_isolated_main_and_drops_old_objects(monkeypatch,tmp_path):
    source=tmp_path/'NMTO-47.1c-work'
    for relative in ['NMTO/m_mkbndsnmto.f90','06.gfort/Makefile.def','SCRIPT/lnkupdt-cmpile.sh',
                     'MAIN/Makefile','MAIN/old.o','Makefile.odep']:
        file=source/relative;file.parent.mkdir(parents=True,exist_ok=True);file.write_text('fixture')
    (tmp_path/'negf').mkdir()
    for name in ['nmto_kmat.py','nmto_negf.py']:(tmp_path/'negf'/name).write_text('fixture')
    monkeypatch.setattr(periodic.sys,'platform','linux')
    def run(argv,cwd,*args,**kwargs):
        assert cwd==source/'pilot-build/MAIN'
        assert not (cwd/'old.o').exists()
        assert 'FC=gfortran -finit-local-zero -std=legacy' in argv
        for name in ['nmbnd.run','lm47.run']:(cwd/name).write_text('binary fixture')
        return {'returncode':0}
    monkeypatch.setattr(periodic,'run',run)
    result=nmto.nmto_build(tmp_path)
    assert len(result['output_files'])==2
    assert (source/'MAIN/old.o').exists()


def test_sns_preparation_rebases_dependencies_and_omits_old_results(tmp_path):
    bundle=tmp_path/'bundle';template=bundle/'cases/O_HCP'
    for relative in ['scf/input','scf/inpge','scf/inpbu','scf/inpch','scf/SCF_STATUS.json',
                     'source_seed/CTRL','source_seed/ATOMIC_POTENTIALS','workflow/run_transport.py']:
        file=template/relative;file.parent.mkdir(parents=True,exist_ok=True);file.write_text('{}')
    bulk=bundle/'NMTO/al-alumina-ies-20261013/bulk-Al';bulk.mkdir(parents=True)
    for name in ['CTRL','Al','ATOMIC_POTENTIALS','SCF_STATUS.json']:(bulk/name).write_text('{}')
    result=nmto.nmto_prepare_sns_case(bundle,'O_HCP',str(tmp_path),'case')
    dest=result['output_path']
    assert not (dest/'scf/SCF_STATUS.json').exists()
    assert json.loads((dest/'scf/inpbu').read_text())['left']=='../bulk-Al'
    assert (dest/'bulk-Al/Al').exists()


def test_adaptive_stage_builds_all_prerequisites_before_start(monkeypatch,tmp_path):
    case=tmp_path/'case';bundle=tmp_path/'bundle'
    for rel in ['scf/ATOMIC_POTENTIALS','source_seed/CTRL','scf/inpge',
                'workflow/run_transport.py','workflow/adaptive_transport.py']:
        file=case/rel;file.parent.mkdir(parents=True,exist_ok=True);file.write_text('{}')
    (case/'scf/SCF_STATUS.json').write_text('{"converged":true}')
    from dptb_pilot.tools.modules.nmto.common import digest
    commands=[]
    def run(argv,*args,**kwargs):
        commands.append(argv)
        output=case/'workflow/thin/transport_scf4'
        if 'adaptive_transport.py' in argv[1]:
            for mesh in [16,32]:assert (output/f'open/E_+0.0000_eV/result_nk{mesh}.json').exists()
            (output/'adaptive').mkdir()
            (output/'adaptive/DATASET.json').write_text('{"converged":true}')
        elif '--prepare-only' not in argv:
            mesh=int(argv[argv.index('--mesh')+1])
            folder=output/'open/E_+0.0000_eV';folder.mkdir(parents=True,exist_ok=True)
            (folder/'operators.npz').write_bytes(b'fixture')
            (folder/f'result_nk{mesh}.json').write_text(json.dumps({'points':[{}]*(mesh**2),
                'source_sha256':digest(case/'scf/ATOMIC_POTENTIALS')}))
        return {'returncode':0}
    monkeypatch.setattr(sns,'run',run)
    # This is a driver-order contract test. Native runs use Linux symlinks;
    # the Windows test does not need link privileges or a native executable.
    if os.name == 'nt':
        monkeypatch.setattr(Path,'symlink_to',lambda self,*a,**k:self.mkdir())
    result=nmto.nmto_run_transport(bundle,case,energies_ev=[0.])
    assert result['dataset_file'].exists()
    assert len(commands)==4
    (case/'scf/ATOMIC_POTENTIALS').write_text('changed potential')
    with pytest.raises(ValueError,match='provenance'):
        nmto.nmto_run_transport(bundle,case,energies_ev=[0.])


def test_open_scf_nonconvergence_is_not_success(monkeypatch,tmp_path):
    case=tmp_path/'case';(case/'scf').mkdir(parents=True)
    for name in ['input','inpge','inpbu','inpch','ATOMIC_POTENTIALS']:(case/'scf'/name).write_text('{}')
    monkeypatch.setattr(sns.sys,'platform','linux')
    def worker(*args):
        (case/'nmto-open-scf.json').write_text('{"converged":false}')
        (case/'scf/SCF_STATUS.json').write_text('{"converged":false}')
        return {}
    monkeypatch.setattr(sns,'worker',worker)
    with pytest.raises(RuntimeError,match='did not converge'):
        nmto.nmto_run_open_scf(tmp_path,case)
