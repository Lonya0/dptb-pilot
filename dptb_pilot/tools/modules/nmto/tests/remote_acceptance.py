"""Reproducible native smoke test in an isolated /opt/nmto-pilot installation.

Run with its venv Python; no SSH credentials are stored here.
"""
from pathlib import Path
import json
import hashlib
import importlib.metadata
import os
import shutil
import subprocess
import sys

ROOT = Path('/opt/nmto-pilot')
REPO = ROOT / 'pilot'
PLUGIN = REPO / 'full_codex_plugin/dptb-pilot-full'
PYTHON = ROOT / 'venv/bin/python'
SOURCE = ROOT / 'src/nmto-new'
BIN = SOURCE / 'NMTO-47.1c-work/pilot-build/MAIN'
RUN_SUFFIX = '-' + sys.argv[2] if len(sys.argv) > 2 else ''
sys.path.insert(0, str(REPO))


def save(file, data):
    file.write_text(json.dumps(data, indent=2) + '\n')


def setup():
    from dptb_pilot.tools.modules.nmto.integration import registry_source
    registry = PLUGIN / 'runtime/registry.py'
    registry.write_text(registry_source(registry.read_text()))
    (ROOT / 'bin').mkdir(exist_ok=True)
    wrapper = ROOT / 'bin/gfortran-legacy'
    wrapper.write_text('#!/bin/sh\nexec /usr/bin/gfortran -fallow-argument-mismatch "$@"\n')
    wrapper.chmod(0o755)
    (ROOT / 'env.sh').write_text(
        f'export PATH={ROOT}/venv/bin:{ROOT}/bin:{BIN}:$PATH\n'
        f'export PYTHONPATH={PLUGIN}:{REPO}\n'
        f'export DPTB_PILOT_REPO_ROOT={REPO}\n'
        f'export DPTB_PILOT_WORKSPACE={ROOT}\n'
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
        'export PYTHONUTF8=1 MPLBACKEND=Agg\n')
    save(ROOT / 'build-args.json', dict(nmto_root=str(SOURCE), layout='legacy',
        fortran_compiler=str(wrapper), timeout_s=1200))


def env():
    return {**os.environ, 'PYTHONPATH': f'{PLUGIN}:{REPO}',
        'DPTB_PILOT_REPO_ROOT': str(REPO), 'DPTB_PILOT_WORKSPACE': str(ROOT),
        'PATH': f'{PYTHON.parent}:{ROOT}/bin:{BIN}:' + os.environ['PATH'],
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}


def call(backend, tool, arguments, label):
    if backend == 'codex':
        command = [str(PYTHON), '-m', 'runtime', '--session-id', 'nmto-native',
            'tool', 'call', tool, '--input-json', json.dumps(arguments), '--confirmed']
        data = None
    else:
        command = [str(PYTHON), '-m', 'runtime.dsh']
        data = json.dumps(dict(version=1, workspace=str(ROOT), host_id='nmto-native',
            session_id='nmto-native', operation='tool.call', approved=True,
            params=dict(name=tool, arguments=arguments)))
    result = subprocess.run(command, input=data, text=True, capture_output=True,
        cwd=ROOT, env=env(), timeout=1800)
    (ROOT / f'reports/{label}.json').write_text(result.stdout)
    (ROOT / f'reports/{label}.stderr').write_text(result.stderr)
    try:
        output = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(result.stderr + result.stdout)
    print(json.dumps(output), flush=True)
    if result.returncode or not output.get('ok'):
        raise RuntimeError(f'{label} failed')
    response = output['data'] if backend == 'codex' else output['data'].get('data', output['data'])
    if response.get('status') != 'succeeded':
        raise RuntimeError(f'{label} did not succeed')
    return output


def prepare(backend):
    work = ROOT / f'runs/{backend}-si{RUN_SUFFIX}'
    (work / 'input').mkdir(parents=True, exist_ok=False)
    shutil.copy2(SOURCE / 'NMTO-47.1c-work/0x.examples/CTRL-0-Si', work / 'input/CTRL')
    steps = [
        dict(id='prepare', tool='nmto_prepare_case', arguments=dict(source_dir='input', output_dir_name='si')),
        dict(id='scf', tool='nmto_run_scf', arguments=dict(work_dir='si', initialize=True,
             empty_spheres=True, nmbnd_executable=str(BIN/'nmbnd.run'), lm47_executable=str(BIN/'lm47.run'), timeout_s=600)),
        dict(id='bands', tool='nmto_run_postprocess', arguments=dict(work_dir='si', task='nmbnd',
             expected_outputs=['BNDS'], executable=str(BIN/'nmbnd.run'), timeout_s=600)),
    ]
    save(work / 'nmto.json', dict(steps=steps))
    return work


def verify():
    records = {}
    for backend in ('codex', 'dsh'):
        work = ROOT / f'runs/{backend}-si{RUN_SUFFIX}'
        state = json.loads((work/'nmto-pipeline.json').read_text())
        assert state['status'] == 'succeeded', state
        assert all(s['status'] == 'succeeded' for s in state['steps'])
        scf = json.loads((work/'si/nmto-scf.json').read_text())
        assert scf['converged'] is True
        evidence = Path(scf['convergence_log'])
        assert 'Jolly' in evidence.read_text()
        bands = work/'si/BNDS'
        assert bands.stat().st_size > 0
        records[backend] = dict(stages=[s['id'] for s in state['steps']],
            converged=True, scf_attempts=scf['attempts'],
            convergence_log=str(evidence), workspace=str(work),
            bands_bytes=bands.stat().st_size,
            bands_sha256=hashlib.sha256(bands.read_bytes()).hexdigest(),
            input_sha256=hashlib.sha256((work/'input/CTRL').read_bytes()).hexdigest())
    assert records['codex']['input_sha256'] == records['dsh']['input_sha256']
    assert records['codex']['bands_sha256'] == records['dsh']['bands_sha256']
    report = dict(status='succeeded', pipelines=records,
        identical_bands=True, python=sys.version,
        packages={name: importlib.metadata.version(name) for name in
                  ('numpy','scipy','matplotlib','pytest','jsonschema')},
        compiler=subprocess.check_output(['/usr/bin/gfortran','--version'],text=True).splitlines()[0],
        compiler_flags=['-fallow-argument-mismatch','-finit-local-zero','-std=legacy','-O2','-fopenmp','-msse2'],
        binaries={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in BIN.glob('*.run')},
        limits=['Periodic silicon smoke test only; no SNS native acceptance.',
                'Not a reproduction of the historical gfortran 8.3 toolchain.',
                'Both plugin Python entry points ran locally on the SSH node; no Slurm/Bohrium job queue.'])
    save(ROOT/'reports/acceptance.json', report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'setup':
        setup()
    elif mode == 'build':
        call('codex', 'nmto_build', json.loads((ROOT/'build-args.json').read_text()), 'native-build')
    elif mode in ('codex', 'dsh'):
        call(mode, 'nmto_run_pipeline', dict(workspace=str(prepare(mode))), mode+'-si-pipeline')
    elif mode == 'verify':
        verify()
