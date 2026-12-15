"""Configure and audit the isolated Linux NMTO image installation.

Run with /opt/nmto-pilot/venv/bin/python after unpacking the source archive.
Does not install system packages or launch large production calculations.
"""
from pathlib import Path
import ctypes
import difflib
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = Path('/opt/nmto-pilot')
SNS = ROOT / 'src/AlOx-NMTO-SNS-20261111'
REPORTS = ROOT / 'reports/full-environment'


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def save(file, data):
    file.write_text(json.dumps(data, indent=2) + '\n')


def configure():
    if not (SNS/'tools/build_server.py').is_file():
        raise FileNotFoundError('Unpack the complete SNS archive first')
    REPORTS.mkdir(parents=True, exist_ok=True)
    state = REPORTS / 'installation-adjustments.json'
    if state.exists():
        raise RuntimeError('Configuration already applied; use audit or inspect the recorded changes')
    changes = []

    def patch(file, old, new):
        source = file.read_text()
        if old not in source:
            raise ValueError(f'Expected source fragment missing: {file}')
        updated = source.replace(old, new)
        changes.append(dict(path=str(file), before=sha(file),
            diff=''.join(difflib.unified_diff(source.splitlines(True),updated.splitlines(True),
                      fromfile=str(file),tofile=str(file)))))
        file.write_text(updated)
        changes[-1]['after'] = sha(file)

    # Linux build scripts contain a historical site's OpenBLAS prefix.
    v2 = SNS/'NMTO/NMTOTRANS/v2'
    for file in [v2/'build.py', *sorted((v2/'adapters/nmto').glob('build*.py'))]:
        if '/data/app/OpenBLAS-0.3.17/lib' in file.read_text():
            patch(file, '/data/app/OpenBLAS-0.3.17/lib', str(ROOT/'openblas/lib'))
    # Resolve source/electrode references relative to the parent case, rather
    # than the invoking shell's cwd, before copying them into a new case.
    patch(SNS/'tools/prepare_2x2.py',
        " source=Path(records['inpch']['native_reference']);seed=read_atomic(Path(records['inpch']['atomic_potentials']))",
        " source=(warm/records['inpch']['native_reference']).resolve();seed=read_atomic((warm/records['inpch']['atomic_potentials']).resolve())\n"
        " for side in ('left','right'):records['inpbu'][side]=str((warm/records['inpbu'][side]).resolve())")
    preserved = []
    for relative in ['NMTO/NMTOIES/build', 'NMTO/NMTO-47.1c/build',
                     'NMTO/NMTO-electronic-clean/build', 'NMTO/NMTOTRANS/v2/build']:
        source = (SNS/relative).resolve()
        if not source.is_relative_to(SNS.resolve()):
            raise ValueError('Build directory escapes installation')
        if source.exists():
            dest = SNS/'archived-prebuilt'/Path(relative)
            dest.parent.mkdir(parents=True, exist_ok=True)
            source.rename(dest)
            preserved.append(str(dest))
    original = ROOT/'env.sh'
    shutil.copy2(original, ROOT/'env.periodic.sh')
    original.write_text(
        '# Source this file in each job shell. All paths are inside the image.\n'
        f'export NMTO_SNS_ROOT={SNS}\n'
        'export NMTO_PROJECT_ROOT="$NMTO_SNS_ROOT/NMTO"\n'
        f'export OPENBLAS_PREFIX={ROOT}/openblas\n'
        f'export NMTOIES_PYTHON={ROOT}/venv/bin/python\n'
        'export FC=/usr/bin/gfortran NMTO_FC=/usr/bin/gfortran\n'
        f'export PATH={ROOT}/venv/bin:{ROOT}/bin:{ROOT}/src/nmto-new/NMTO-47.1c-work/pilot-build/MAIN:$NMTO_PROJECT_ROOT/NMTOIES/bin:$PATH\n'
        f'export PYTHONPATH={ROOT}/pilot/full_codex_plugin/dptb-pilot-full:{ROOT}/pilot:$NMTO_PROJECT_ROOT/NMTOIES/python:$NMTO_PROJECT_ROOT/NMTOTRANS/v2/python:$NMTO_SNS_ROOT/SNS/al_alumina_josephson_20261014\n'
        'export LD_LIBRARY_PATH="$OPENBLAS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n'
        f'export DPTB_PILOT_REPO_ROOT={ROOT}/pilot\n'
        f'export DPTB_PILOT_WORKSPACE={ROOT}\n'
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n'
        'export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg\n')
    wrapper = ROOT/'bin/nmto-run'
    wrapper.write_text('#!/bin/bash\nset -e\nsource /opt/nmto-pilot/env.sh\nexec "$@"\n')
    wrapper.chmod(0o755)
    save(state, dict(source_adjustments=changes, archived_prebuilt=preserved, env_sha256=sha(original)))
    print('Configured', SNS)


def audit():
    for name in ['numpy','scipy','matplotlib','pytest','jsonschema','dpdispatcher',
                 'nmtoies.native','nmtotrans_v2.atomic_transport','josephson',
                 'runtime.remote_worker','dptb_pilot.tools.modules.nmto']:
        importlib.import_module(name)
    executables = {}
    for name in ['gfortran','make','bash','gnuplot','nmtoies','lm47.run','nmbnd.run',
                 'gnubnd.run','gnudos.run','gnufs.run','gnuorb.run']:
        executable = shutil.which(name)
        if executable is None:
            raise FileNotFoundError(name)
        executables[name] = executable
    build = json.loads((SNS/'BUILD_STATUS.json').read_text())
    assert build['build_passed'] is True
    native = {}
    for item in build['libraries']:
        file = SNS/item['path']
        assert sha(file) == item['sha256'], file
        output = subprocess.check_output(['ldd',str(file)],text=True)
        if 'not found' in output:
            raise RuntimeError(output)
        ctypes.CDLL(str(file))
        native[item['path']] = dict(sha256=sha(file),ldd=output)
    assert native
    programs = {}
    program_roots = [ROOT/'src/nmto-new/NMTO-47.1c-work/pilot-build/MAIN',
                     SNS/'NMTO/NMTO-47.1c/build/linux/MAIN',
                     SNS/'NMTO/NMTO-electronic-clean/build/serial/MAIN']
    for directory in program_roots:
        for name in ['lm47.run','nmbnd.run','gnubnd.run','gnudos.run','gnufs.run','gnuorb.run']:
            file = directory/name
            if not file.is_file():
                raise FileNotFoundError(file)
            output = subprocess.check_output(['ldd',str(file)],text=True)
            if 'not found' in output:
                raise RuntimeError(output)
            programs[str(file)] = dict(sha256=sha(file),ldd=output)
    # The release omits historical magnetic Cu/Co/Fe/Cr benchmark inputs.
    # Preserve their failures as data gaps, never count them as passed tests.
    groups = []
    missing_paths = [
        'NMTO/NMTOIES/examples/cocu111/ATOMIC_POTENTIALS',
        'NMTO/NMTOIES/examples/cu111/ATOMIC_POTENTIALS',
        'NMTO/NMTOTRANS/v2/validation/nmtoies-fecr001-20261013/fecr001/pot/left.atomic',
        'NMTO/NMTOTRANS/v2/validation/cocu_fecr_fpot1_20261009/case-CoCu/pot/interface.atomic']
    for name in ['nmtoies_tests','transport_test_core','transport_test_native_qz',
                 'transport_test_multisite_connection','transport_test_heterogeneous',
                 'transport_test_atomic_profile','transport_test_model_contract',
                 'transport_test_atomic_tangent','transport_test_preparation_optimizations']:
        log = SNS/'logs'/f'{name}.log'
        text = log.read_text()
        count = int(re.search(r'Ran (\d+) test',text)[1])
        errors = re.search(r'FAILED \(errors=(\d+)\)',text)
        nerrors = int(errors[1]) if errors else 0
        skipped = re.search(r'skipped=(\d+)',text)
        nskipped = int(skipped[1]) if skipped else 0
        if nerrors:
            lines = [x for x in text.splitlines() if x.startswith('FileNotFoundError:')]
            assert len(lines)==nerrors and all(any(str(SNS/p) in line for p in missing_paths) for line in lines), text
        else:
            assert re.search(r'^OK(?: \(skipped=\d+\))?$',text,re.M), text
        groups.append(dict(name=name,total=count,passed=count-nerrors-nskipped,
                           missing_reference_errors=nerrors,skipped=nskipped,log=str(log)))
    remaining=json.loads((REPORTS/'remaining-native-tests.json').read_text())
    assert next(x for x in remaining if x['test']=='josephson_limits')['returncode']==0
    bulk=json.loads((REPORTS/'native-bulk-Al.json').read_text())
    assert bulk['bulk_Al_native_HS_passed'] is True
    cases=json.loads((REPORTS/'verified-2x2-cases.json').read_text())
    assert len(cases)==6 and all(x['input_validated'] and x['mapped_hot_start_verified'] for x in cases)
    verification=dict(groups=groups,full_reference_suite_passed=not any(x['missing_reference_errors'] or x['skipped'] for x in groups),
        unavailable_reference_paths=[str(SNS/p) for p in missing_paths if not (SNS/p).exists()],
        native_bulk_Al=bulk,prepared_cases=cases,josephson_limits_passed=True)
    replay = json.loads((REPORTS/'cpr-replay.json').read_text())
    assert len(replay) == 3 and all(0 <= error < 1e-7 for row in replay.values() for error in row.values())
    record = dict(status='software_ready',root=str(ROOT),sns_root=str(SNS),
        executables=executables,libraries=native,programs=programs,software_dependencies_verified=True,
        python=sys.version,packages={x:importlib.metadata.version(x) for x in
        ['numpy','scipy','matplotlib','pytest','jsonschema','bohr-agent-sdk','dpdispatcher']},
        compiler=subprocess.check_output(['gfortran','--version'],text=True).splitlines()[0],
        native_acceptance=verification,cpr_replay=replay,
        required_image_paths=[str(ROOT),'/opt/mamba','/usr/lib/x86_64-linux-gnu'],
        scope='Software installation and bundled native regression tests; not a full physical-system convergence study')
    save(REPORTS/'software-readiness.json',record)
    print(json.dumps(record,indent=2))


def repair_test_fixture():
    """Keep the geometry assertions while using a text fixture actually shipped."""
    file = SNS/'NMTO/NMTOIES/tests/test_geometry.py'
    source = file.read_text()
    old = "template=Path(__file__).resolve().parents[1]/'examples/cocu111/bulk/Cu/CTRL'"
    new = ("# Text-only geometry test: the release omits the Cu example CTRL.\n"
           "        template=Path(__file__).resolve().parents[2]/'al-alumina-ies-20261013/bulk-Al/CTRL'")
    if old not in source:
        raise ValueError('Unexpected geometry test source')
    updated = source.replace(old,new).replace(
        "template.read_text().replace('Cu',label).replace('Z=29',f'Z={z}')",
        "template.read_text().replace('Al',label).replace('Z=13',f'Z={z}')")
    item = dict(path=str(file), before=sha(file),
        reason='Missing released Cu text fixture; use shipped Al CTRL solely for synthetic geometry formatting, retaining every assertion. No radial or physical calculation uses this replacement.',
        diff=''.join(difflib.unified_diff(source.splitlines(True),updated.splitlines(True),fromfile=str(file),tofile=str(file))))
    file.write_text(updated)
    item['after'] = sha(file)
    state=REPORTS/'installation-adjustments.json'
    data=json.loads(state.read_text());data['source_adjustments'].append(item);save(state,data)
    print('Repaired text-only test fixture')


if __name__=='__main__':
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Linux installation only')
    {'configure':configure,'audit':audit,'repair-test-fixture':repair_test_fixture}[sys.argv[1]]()
