"""Periodic NMTO preparation, compilation, SCF and postprocessing."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Literal

from .common import digest, environment, inside, lock, path, positive, require, run, save
from .kmat import nmto_validate_kmat


def nmto_environment_check(nmto_root: Path | None = None, sns_root: Path | None = None) -> dict:
    """Inspect the executing host without installing software or launching calculations.

    Parameters
    ----------
    nmto_root : Path, optional
        Extracted nmto-new tree, for checking the patched legacy solver.
    sns_root : Path, optional
        Extracted AlOx-NMTO-SNS-20261111 installation, for native library checks.
    """
    executables = {x: shutil.which(x) for x in ('gfortran', 'make', 'bash', 'nmbnd.run', 'lm47.run')}
    packages = {x: importlib.util.find_spec(x) is not None for x in ('numpy', 'scipy', 'matplotlib')}
    libraries = {}
    if sns_root:
        root = path(sns_root)
        for name in ('NMTO/NMTOIES/build/libnmtoies.so', 'NMTO/NMTOTRANS/v2/build/libnt2_atomic_profile.so'):
            file = root / name
            libraries[name] = {'exists': file.is_file(), 'sha256': digest(file) if file.is_file() else None}
    return dict(platform=sys.platform, python=sys.version, python_executable=sys.executable,
                executables=executables, python_packages=packages, native_libraries=libraries,
                nmto_root=str(path(nmto_root)) if nmto_root else None,
                native_execution_supported=sys.platform.startswith('linux'),
                notes=['Legacy nmto-new was built with gfortran 8.3 and -finit-local-zero -std=legacy.',
                       'NMTOIES/NMTOTRANS use GNU Fortran >=10, OpenBLAS/LAPACK and Linux shared libraries.',
                       'Presence is not a native ABI validation; run the packaged verify_server.py after building.',
                       'The full Pilot remote worker needs Python >=3.11 and its existing executor dependencies.'])


def nmto_validate_inputs(nmto_root: Path, layout: Literal['legacy', 'sns'] = 'legacy') -> dict:
    """Check the expected source layout before any calculation.

    Parameters
    ----------
    nmto_root : Path
        Extracted nmto-new or AlOx-NMTO-SNS-20261111 root.
    layout : str
        legacy checks the KMAT path; sns checks the NMTOIES/NMTOTRANS path.
    """
    root = path(nmto_root)
    if layout == 'legacy':
        files = ['NMTO-47.1c-work/NMTO/m_mkbndsnmto.f90', 'NMTO-47.1c-work/06.gfort/Makefile.def',
                 'NMTO-47.1c-work/SCRIPT/lnkupdt-cmpile.sh', 'negf/nmto_kmat.py', 'negf/nmto_negf.py']
    elif layout == 'sns':
        files = ['tools/build_server.py', 'tools/verify_server.py', 'NMTO/NMTOIES/python/nmtoies/multisite_scf.py',
                 'NMTO/NMTOTRANS/v2/python/nmtotrans_v2/atomic_transport.py', 'cases/O_HCP/workflow/run_transport.py']
    else:
        raise ValueError('layout must be legacy or sns')
    missing = [f for f in files if not (root / f).is_file()]
    return dict(status='invalid' if missing else 'succeeded', root=root, layout=layout, missing=missing,
                source_hashes={f: digest(root / f) for f in files if (root / f).is_file()})


def nmto_build(nmto_root: Path, layout: Literal['legacy', 'sns'] = 'legacy',
               fortran_compiler: str = 'gfortran', lapack_flags: str = '-llapack -lblas',
               timeout_s: int = 7200) -> dict:
    """Build NMTO in its own source tree; SNS uses the shipped native build driver.

    Parameters
    ----------
    nmto_root : Path
        Extracted source installation; builds write only into this tree.
    layout : str
        legacy or sns. SNS requires OPENBLAS_PREFIX in the remote profile.
    fortran_compiler : str
        Executable path for the legacy compiler (no shell or launcher).
    lapack_flags : str
        Legacy Makefile linker flags; normally -llapack -lblas.
    timeout_s : int
        Timeout for each build command.
    """
    root = path(nmto_root)
    check = nmto_validate_inputs(root, layout)
    if check['missing']:
        raise FileNotFoundError(str(check['missing']))
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Native NMTO builds require Linux; submit this tool to a Linux remote profile')
    with lock(root):
        if layout == 'sns':
            if not os.environ.get('OPENBLAS_PREFIX'):
                raise ValueError('Set OPENBLAS_PREFIX for the SNS build')
            record = run([sys.executable, str(root / 'tools/build_server.py')], root, 'build-sns', timeout_s, environment(root))
            require(root, 'BUILD_STATUS.json')
            status = json.loads((root / 'BUILD_STATUS.json').read_text())
            if status.get('build_passed') is not True:
                raise RuntimeError('SNS native build did not report build_passed')
            outputs = [root / 'BUILD_STATUS.json']
        else:
            # Recreate only the isolated build directory. Copying avoids archive symlink
            # loss on Windows and avoids invoking the reference recursive shell linker.
            source = root / 'NMTO-47.1c-work'
            build = source / 'pilot-build'
            build.mkdir(exist_ok=False)
            for folder in source.iterdir():
                if folder.is_dir() and folder.name[0].isupper():
                    shutil.copytree(folder, build / folder.name,
                                    ignore=shutil.ignore_patterns('*.o', '*.mod', '*.run', 'ooo.dep'))
            shutil.copy2(source / 'Makefile.odep', build / 'Makefile.odep')
            shutil.copy2(source / '06.gfort/Makefile.def', build / 'Makefile.def')
            record = run(['make', f'FC={fortran_compiler} -finit-local-zero -std=legacy',
                          f'LAPACK_LIB={lapack_flags}', f'LNK1={lapack_flags}'], build / 'MAIN', 'build', timeout_s)
            require(build / 'MAIN', 'lm47.run', 'nmbnd.run')
            outputs = [build / 'MAIN/lm47.run', build / 'MAIN/nmbnd.run']
        return dict(status='succeeded', **record, output_files=outputs)


def nmto_prepare_case(source_dir: Path, work_path: str = '.', output_dir_name: str = 'nmto_case') -> dict:
    """Copy a prepared periodic or open-boundary case into a new calculation directory.

    Parameters
    ----------
    source_dir : Path
        A self-contained prepared case. For periodic NMTO this contains CTRL and atomic files.
    work_path : str
        Output parent on the executing host.
    output_dir_name : str
        New child directory, never overwritten.
    """
    source = path(source_dir)
    if not source.is_dir():
        raise NotADirectoryError(source)
    if output_dir_name in ('', '.', '..') or Path(output_dir_name).name != output_dir_name:
        raise ValueError('output_dir_name must be one directory name')
    dest = path(work_path) / output_dir_name
    if dest.is_relative_to(source) or source.is_relative_to(dest):
        raise ValueError('Source and output directories must not overlap')
    # Do not copy links whose target will silently remain in a different run.
    for item in source.rglob('*'):
        if item.is_symlink():
            raise ValueError(f'Case must be self-contained (materialize symlinks first): {item}')
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__', '.nmto-pilot.lock'))
    report = save(dest / 'nmto-source.json', {'source': str(source), 'source_files': {
        str(f.relative_to(source)): digest(f) for f in source.rglob('*') if f.is_file() and f.stat().st_size < 1024 * 1024}})
    return dict(status='succeeded', output_path=dest, provenance=report)


def _logs(work: Path) -> list[Path]:
    text = (work / 'CTRL').read_text(errors='replace')
    text = '\n'.join(line.split('#')[0].split('!')[0] for line in text.splitlines())
    names = re.findall(r'\b(?:OUTPUT|ERR)\s*=\s*([^\s]+)', text, re.I)
    return list(dict.fromkeys(inside(work, n.strip('"\'')) for n in names))


def _archive(files: list[Path], directory: Path) -> None:
    for i, file in enumerate(files):
        if file.exists():
            if not file.is_file():
                raise ValueError(f'Expected an output file: {file}')
            directory.mkdir(parents=True, exist_ok=True)
            file.rename(directory / f'{i}-{file.name}')


def nmto_run_scf(work_dir: Path, nmbnd_executable: str = 'nmbnd.run',
                 lm47_executable: str = 'lm47.run', initialize: bool = False,
                 empty_spheres: bool = False, max_restarts: int = 20, timeout_s: int = 7200) -> dict:
    """Run periodic SCF and require a fresh Jolly good show convergence marker.

    Parameters
    ----------
    work_dir : Path
        Isolated case containing CTRL and any required atomic potential files.
    nmbnd_executable : str
        Installed nmbnd.run path on the executing host.
    lm47_executable : str
        Installed lm47.run path on the executing host.
    initialize : bool
        Run lmctl and lmhart before SCF for a new case.
    empty_spheres : bool
        Also run lmes between lmctl and lmhart; requires initialize and suitable FINDES inputs.
    max_restarts : int
        Maximum explicit IDXDN restart attempts. Nonconvergence is an error.
    timeout_s : int
        Timeout per executable invocation.
    """
    work = path(work_dir)
    require(work, 'CTRL')
    positive(max_restarts, 'max_restarts')
    if empty_spheres and not initialize:
        raise ValueError('empty_spheres requires initialize=True')
    records = []
    with lock(work):
        save(work / 'nmto-scf.json', {'status': 'running', 'converged': False})
        if initialize:
            for stage in (['lmctl', 'lmes', 'lmctl', 'lmhart'] if empty_spheres else ['lmctl', 'lmhart']):
                records.append(run([lm47_executable, stage], work, stage, timeout_s))
        for attempt in range(max_restarts):
            logfiles = _logs(work)
            import uuid
            _archive(logfiles, work / '.nmto-history' / uuid.uuid4().hex)
            record = run([nmbnd_executable, 'nm'], work, 'scf', timeout_s, accepted_codes=tuple(range(256)))
            records.append(record)
            text = '\n'.join(f.read_text(errors='replace') for f in [record['log_path'], *logfiles] if f.is_file())
            if record['returncode'] == 0 and re.search(r'Jolly[.\s]+good[.\s]+show!', text, re.I):
                # Native postprocessing rewrites CTRL's OUTPUT file. Preserve the
                # actual convergence evidence before any later stage can do so.
                evidence = work / f'nmto-scf-converged-{uuid.uuid4().hex[:8]}.log'
                evidence.write_text(text, encoding='utf-8')
                result = dict(status='succeeded', converged=True, attempts=attempt + 1, commands=records,
                              output_path=work, convergence_log=evidence,
                              output_files=[f for f in logfiles if f.is_file()])
                result['report_path'] = save(work / 'nmto-scf.json', result)
                return result
            if not re.search(r'RESTART[.\s]+nm[.\s]+command|IDXDN.*RESTART', text, re.I):
                raise RuntimeError(f'NMTO failed or did not converge; see {record["log_path"]}')
    raise RuntimeError(f'NMTO restart limit ({max_restarts}) reached without convergence')


def nmto_run_postprocess(work_dir: Path,
                         task: Literal['nmbnd', 'nmdos', 'nmfs', 'gnubnd', 'gnudos', 'gnufs', 'gnuorb', 'lmscell', 'lmbnd'],
                         expected_outputs: list[str], executable: str | None = None,
                         stdin_text: str | None = None, timeout_s: int = 7200) -> dict:
    """Run NMTO bands, DOS, Fermi-surface/orbital export, or LMTO supercell helpers.

    Parameters
    ----------
    work_dir : Path
        Isolated prepared case; nmbnd/nmdos/nmfs require a converged nmto-scf.json.
    task : str
        Native task or export program, selected from the supported enum.
    expected_outputs : list[str]
        Required fresh relative output files (e.g. BNDS, DOS2, BNDS.DAT, DOS.DAT).
        Required explicitly because export names vary between native versions.
    executable : str, optional
        Installed executable path; defaults to nmbnd.run, lm47.run or task.run.
    stdin_text : str, optional
        Complete interactive input for GNU export helpers, including newlines.
    timeout_s : int
        Native process timeout.
    """
    import uuid
    work = path(work_dir)
    allowed = {'nmbnd', 'nmdos', 'nmfs', 'gnubnd', 'gnudos', 'gnufs', 'gnuorb', 'lmscell', 'lmbnd'}
    if task not in allowed or not expected_outputs:
        raise ValueError('A supported task and nonempty expected_outputs are required')
    require(work, 'CTRL')
    if task in {'nmbnd', 'nmdos', 'nmfs'}:
        require(work, 'nmto-scf.json')
        if json.loads((work / 'nmto-scf.json').read_text()).get('converged') is not True:
            raise ValueError('SCF must converge before postprocessing')
    outputs = [inside(work, f) for f in expected_outputs]
    if any(f == work / 'CTRL' or f.suffix == '.json' for f in outputs):
        raise ValueError('expected_outputs must not overwrite CTRL or JSON provenance')
    if task.startswith('gnu'):
        if stdin_text is None:
            raise ValueError('GNU export requires explicit stdin_text for interactive prompts')
        argv = [executable or task + '.run']
    else:
        argv = [executable or ('lm47.run' if task.startswith('lm') else 'nmbnd.run'), task]
    with lock(work):
        _archive(outputs, work / '.nmto-history' / uuid.uuid4().hex)
        record = run(argv, work, task, timeout_s, stdin=stdin_text)
        for file in outputs:
            if not file.is_file() or not file.stat().st_size:
                raise RuntimeError(f'Expected fresh nonempty output was not produced: {file}')
    return dict(status='succeeded', task=task, output_files=outputs, **record)


def nmto_export_kmat(work_dir: Path, nmbnd_executable: str = 'nmbnd.run',
                     mode: Literal['nmrs', 'nmbnd'] = 'nmrs', timeout_s: int = 7200) -> dict:
    """Export a fresh KMAT with z-dumphk after periodic SCF; validate the complete output.

    Parameters
    ----------
    work_dir : Path
        Converged periodic case with CTRL and atomic potentials.
    nmbnd_executable : str
        Patched v1.0/v1.1 nmbnd.run executable path.
    mode : str
        nmrs for full-BZ transport; nmbnd for SYML band validation only.
    timeout_s : int
        Timeout for export.
    """
    work = path(work_dir)
    require(work, 'CTRL', 'nmto-scf.json')
    if json.loads((work / 'nmto-scf.json').read_text()).get('converged') is not True:
        raise ValueError('Periodic SCF must converge before export')
    if mode not in ('nmrs', 'nmbnd'):
        raise ValueError('mode must be nmrs or nmbnd')
    ctrl = (work / 'CTRL').read_text(errors='replace')
    if re.search(r'\bRDOH\s*=\s*T|\bDRS\s*=\s*T', ctrl, re.I):
        raise ValueError('KMAT export requires RDOH=F and DRS=F')
    for var in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE'):
        if int(os.environ.get(var, '1')) > 1:
            raise ValueError('KMAT export supports one MPI rank only')
    with lock(work):
        import uuid
        _archive([work / 'KMAT'], work / '.nmto-history' / uuid.uuid4().hex)
        flag = work / 'z-dumphk'
        existed = flag.exists()
        flag.touch()
        try:
            record = run([nmbnd_executable, mode], work, 'export-kmat', timeout_s)
        finally:
            if not existed:
                flag.unlink(missing_ok=True)
        result = nmto_validate_kmat(work / 'KMAT', for_transport=(mode == 'nmrs'))
        result.update(command=record, mode=mode)
        result['report_path'] = save(work / 'nmto-kmat.json', result)
        return result
