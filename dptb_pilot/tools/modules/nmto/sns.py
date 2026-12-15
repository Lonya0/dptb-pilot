"""Adapters for the prepared AlOx NMTOIES/NMTOTRANS reference cases."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Literal

from .common import digest, environment, inside, lock, path, positive, require, run, save, worker


def nmto_prepare_sns_case(sns_root: Path, case: Literal['O_HCP', 'O_FCC', 'O_OT'],
                          work_path: str = '.', output_dir_name: str = 'nmto_sns',
                          periodic_source: Path | None = None) -> dict:
    """Prepare an isolated packaged AlOx case, including portable bulk/source inputs.

    Parameters
    ----------
    sns_root : Path
        AlOx-NMTO-SNS-20261111 installation root.
    case : str
        Prepared geometry: O_HCP, O_FCC or O_OT. Geometry is not inferred from names.
    work_path : str
        Output parent on the executing host.
    output_dir_name : str
        New directory name; existing calculations are never overwritten.
    periodic_source : Path, optional
        Matched periodic source containing CTRL, atomic files and ATOMIC_POTENTIALS.
        Omit to use the packaged source_seed. NMTOIES validates geometry consistency.
    """
    bundle = path(sns_root)
    if case not in ('O_HCP', 'O_FCC', 'O_OT'):
        raise ValueError('Unsupported prepared AlOx case')
    if output_dir_name in ('', '.', '..') or Path(output_dir_name).name != output_dir_name:
        raise ValueError('output_dir_name must be one directory name')
    template = bundle / 'cases' / case
    require(template, 'scf/input', 'scf/inpge', 'scf/inpbu', 'scf/inpch', 'workflow/run_transport.py')
    seed = path(periodic_source) if periodic_source else template / 'source_seed'
    require(seed, 'CTRL', 'ATOMIC_POTENTIALS')
    bulk = bundle / 'NMTO/al-alumina-ies-20261013/bulk-Al'
    require(bulk, 'CTRL', 'ATOMIC_POTENTIALS', 'SCF_STATUS.json')
    dest = path(work_path) / output_dir_name
    if dest.is_relative_to(bundle) or bundle.is_relative_to(dest) or dest.is_relative_to(seed):
        raise ValueError('New case must be outside source installation and seed')
    dest.mkdir(parents=True, exist_ok=False)
    for src, name in ((seed, 'source_seed'), (bulk, 'bulk-Al')):
        target = dest / name
        target.mkdir()
        for file in src.iterdir():
            if file.is_file() and not file.name.startswith(('STR', '.')) and file.suffix not in ('.so', '.npz'):
                shutil.copy2(file, target / file.name)
    (dest / 'scf').mkdir()
    for name in ('input', 'inpge', 'inpbu', 'inpch'):
        shutil.copy2(template / 'scf' / name, dest / 'scf' / name)
    electrodes = json.loads((dest / 'scf/inpbu').read_text())
    electrodes.update(left='../bulk-Al', right='../bulk-Al')
    save(dest / 'scf/inpbu', electrodes)
    charge = json.loads((dest / 'scf/inpch').read_text())
    charge.update(native_reference='../source_seed', atomic_potentials='../source_seed/ATOMIC_POTENTIALS')
    save(dest / 'scf/inpch', charge)
    (dest / 'workflow').mkdir()
    for file in (template / 'workflow').glob('*.py'):
        shutil.copy2(file, dest / 'workflow' / file.name)
    result = dict(status='succeeded', case=case, output_path=dest,
                  source_atomic_sha256=digest(seed / 'ATOMIC_POTENTIALS'),
                  bulk_atomic_sha256=digest(bulk / 'ATOMIC_POTENTIALS'),
                  scope='Prepared nonmagnetic scalar-relativistic AlOx geometry; frozen bulk Al electrodes')
    result['report_path'] = save(dest / 'nmto-preparation.json', result)
    return result


def nmto_run_open_scf(sns_root: Path, case_dir: Path, restart: bool = False,
                      max_rounds: int = 180, timeout_s: int = 86400) -> dict:
    """Run NMTOIES open-boundary SCF and require its actual convergence report.

    Parameters
    ----------
    sns_root : Path
        Built AlOx-NMTO-SNS-20261111 installation.
    case_dir : Path
        Isolated prepared case containing scf and source_seed.
    restart : bool
        Resume only a matching native checkpoint; default is a cold calculation.
    max_rounds : int
        Maximum SCF rounds for this invocation.
    timeout_s : int
        Process timeout in seconds.
    """
    bundle, case = path(sns_root), path(case_dir)
    require(case, 'scf/input', 'scf/inpge', 'scf/inpbu', 'scf/inpch')
    positive(max_rounds, 'max_rounds')
    if not sys.platform.startswith('linux'):
        raise RuntimeError('NMTOIES requires a Linux native environment')
    with lock(case):
        save(case / 'nmto-open-scf.json', {'status': 'running', 'converged': False})
        record = worker('open_scf', dict(case_dir=str(case), restart=restart, max_rounds=max_rounds), case, timeout_s, bundle)
        report = case / 'nmto-open-scf.json'
        require(case, report.name, 'scf/SCF_STATUS.json', 'scf/ATOMIC_POTENTIALS')
        state = json.loads(report.read_text())
        if state.get('converged') is not True:
            raise RuntimeError('Open-boundary SCF did not converge')
    return dict(status='succeeded', converged=True, output_path=case, report_path=report, **record)


def nmto_run_transport(sns_root: Path, case_dir: Path, energies_ev: list[float] | None = None,
                       mesh: int = 16, adaptive: bool = True, workers: int = 4,
                       max_rounds: int = 40, tolerance: float = .01, timeout_s: int = 86400) -> dict:
    """Build energy operators, solve a full normal-state mesh, and optionally refine it.

    Parameters
    ----------
    sns_root : Path
        Built AlOx-NMTO-SNS-20261111 installation.
    case_dir : Path
        Isolated case with converged scf and the packaged workflow scripts.
    energies_ev : list[float], optional
        Energies relative to EF; default five points -1.8,-0.2,0,+0.2,+1.8 meV.
    mesh : int
        Uniform mesh dimension. Adaptive driver supports 16 or 48.
    adaptive : bool
        Refine the zero-energy mesh and require DATASET.json convergence.
    workers : int
        Adaptive worker count; operator preparation is always serial.
    max_rounds : int
        Adaptive refinement round limit. Reaching it is not convergence.
    tolerance : float
        Positive relative adaptive error tolerance.
    timeout_s : int
        Timeout per driver call.
    """
    import math
    bundle, case = path(sns_root), path(case_dir)
    for value, name in ((mesh, 'mesh'), (workers, 'workers'), (max_rounds, 'max_rounds'), (tolerance, 'tolerance')):
        positive(value, name)
    if adaptive and mesh not in (16, 48):
        raise ValueError('Adaptive reference driver requires base mesh 16 or 48')
    energies = energies_ev if energies_ev is not None else [-.0018, -.0002, 0., .0002, .0018]
    if not energies or not all(math.isfinite(e) for e in energies) or 0. not in energies:
        raise ValueError('Finite energies including zero are required')
    if len({f'{e:+.4f}' for e in energies}) != len(energies):
        raise ValueError('Energy values collide in the reference four-decimal directory format')
    require(case, 'scf/SCF_STATUS.json', 'scf/ATOMIC_POTENTIALS', 'workflow/run_transport.py')
    if json.loads((case / 'scf/SCF_STATUS.json').read_text()).get('converged') is not True:
        raise ValueError('SCF must converge before transport')
    own_status = case / 'nmto-open-scf.json'
    if own_status.is_file() and json.loads(own_status.read_text()).get('converged') is not True:
        raise ValueError('The most recent NMTOIES invocation has not converged')
    work = case / 'workflow'
    output = work / 'thin/transport_scf4'
    # Code/data fingerprints reject stale caches after a potential or driver change.
    fingerprint = {str(f.relative_to(case)): digest(f) for f in [case / 'scf/ATOMIC_POTENTIALS',
                    case / 'scf/inpge', case / 'source_seed/CTRL', *sorted(work.glob('*.py'))]}
    with lock(case):
        provenance = output / 'nmto-inputs.json'
        if output.exists() and any(output.iterdir()):
            if not provenance.is_file() or json.loads(provenance.read_text()) != fingerprint:
                raise ValueError('Transport cache provenance mismatch; prepare a new isolated case')
        save(provenance, fingerprint)
        target = work / 'thin/scf_nk4'
        if target.exists():
            if not target.is_symlink() or target.resolve() != (case / 'scf').resolve():
                raise ValueError('Unexpected transport SCF binding')
        else:
            target.symlink_to(case / 'scf', target_is_directory=True)
        env = environment(bundle)
        driver = work / 'run_transport.py'
        base = [sys.executable, str(driver), '--case', 'thin', '--scf-mesh', '4', '--mesh', str(mesh)]
        records = [run([*base, '--energies', *(str(e) for e in energies), '--prepare-only'], work, 'operators', timeout_s, env)]
        records.append(run([*base, '--energies', *(str(e) for e in energies)], work, 'transport', timeout_s, env))
        # The adaptive reference waits for these prerequisites. Build them before
        # starting it so a missing nk32 report cannot cause an unbounded wait.
        if adaptive:
            for prerequisite in ((16, 32, 48) if mesh == 48 else (16, 32)):
                if prerequisite != mesh:
                    records.append(run([sys.executable, str(driver), '--case', 'thin', '--scf-mesh', '4',
                                        '--mesh', str(prerequisite), '--energies', '0'],
                                       work, f'transport-nk{prerequisite}', timeout_s, env))
        reports = []
        source_hash = digest(case / 'scf/ATOMIC_POTENTIALS')
        for energy in energies:
            folder = output / 'open' / f'E_{energy:+.4f}_eV'
            report = folder / f'result_nk{mesh}.json'
            require(folder, report.name, 'operators.npz')
            data = json.loads(report.read_text())
            if len(data.get('points', [])) != mesh**2 or data.get('source_sha256') != source_hash:
                raise RuntimeError('Incomplete mesh or mismatched source in normal-state report')
            reports.append(report)
        dataset = None
        if adaptive:
            records.append(run([sys.executable, str(work / 'adaptive_transport.py'), 'thin', '--workers', str(workers),
                                '--base-mesh', str(mesh), '--max-rounds', str(max_rounds), '--tolerance', str(tolerance)],
                               work, 'adaptive', timeout_s, env))
            dataset = output / 'adaptive/DATASET.json'
            if not dataset.is_file() or json.loads(dataset.read_text()).get('converged') is not True:
                raise RuntimeError('Adaptive mesh has not converged; inspect DATASET.json before continuing')
    return dict(status='succeeded', output_path=output, open_dir=output / 'open', dataset_file=dataset,
                report_files=reports, commands=records)
