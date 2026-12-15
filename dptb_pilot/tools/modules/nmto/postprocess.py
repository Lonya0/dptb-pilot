"""NMTO-specific transport and CPR postprocessing entry points."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from .common import digest, path, positive, require, save, worker
from .kmat import nmto_validate_kmat


def new_output(parent: str, name: str, sources: list[Path]) -> Path:
    if name in ('', '.', '..') or Path(name).name != name:
        raise ValueError('output_dir_name must be a single directory name')
    dest = path(parent) / name
    for source in sources:
        if dest == source or source.is_relative_to(dest):
            raise ValueError('Output directory cannot contain an input')
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def nmto_run_negf(kmat_file: Path, energies_ry: list[float],
                   axis: int = 2, isp: int = 0, layers: int = 6,
                   eta_lead: float = 1e-5, unitarity_tolerance: float = 1e-6,
                   work_path: str = '.', output_dir_name: str = 'nmto_negf', timeout_s: int = 7200) -> dict:
    """Compute clean-wire T(E), S(E) and O-weighted DOS from the supplied KMAT library.

    This is the example's one-cell principal-layer model at transverse Gamma,
    not a general heterogeneous AlOx device. Long-range axial hopping is rejected.

    Parameters
    ----------
    kmat_file : Path
        Full-BZ KMAT v1.0 or v1.1.
    energies_ry : list[float]
        Sample energies within ENU coverage, in Ry on the NMTO energy zero.
    axis : int
        Transport lattice axis 0, 1 or 2.
    isp : int
        Zero-based spin index.
    layers : int
        Number of principal layers in the clean device.
    eta_lead : float
        Positive retarded lead broadening; device broadening is zero.
    unitarity_tolerance : float
        Maximum accepted S-matrix unitarity error.
    work_path : str
        Output parent on executing host.
    output_dir_name : str
        New output directory name.
    timeout_s : int
        Worker timeout.
    """
    import math
    kmat = path(kmat_file)
    info = nmto_validate_kmat(kmat, for_transport=True)['header']
    if axis not in (0, 1, 2) or not 0 <= isp < info['nsp'] or layers < 2:
        raise ValueError('Invalid axis, spin index or layer count')
    for value, name in ((eta_lead, 'eta_lead'), (unitarity_tolerance, 'unitarity_tolerance')):
        positive(value, name)
    if not energies_ry or any(not math.isfinite(e) or e < info['energies_ry'][0] or e > info['energies_ry'][-1] for e in energies_ry):
        raise ValueError('energies_ry must be finite and inside ENU coverage; extrapolation is disabled')
    dest = new_output(work_path, output_dir_name, [kmat])
    config = dict(kmat_file=str(kmat), energies_ry=energies_ry, axis=axis, isp=isp,
                  layers=layers, eta_lead=eta_lead, unitarity_tolerance=unitarity_tolerance, output=str(dest))
    record = worker('negf', config, dest, timeout_s)
    require(dest, 'transmission.dat', 'scattering.npz', 'summary.json')
    return dict(status='succeeded', output_path=dest, transmission_file=dest / 'transmission.dat',
                scattering_file=dest / 'scattering.npz', report_path=dest / 'summary.json', **record)


def nmto_run_supercurrent(sns_root: Path, transport_dir: Path,
                           model: Literal['full', 'firstorder', 'frozen'] = 'full',
                           gap_ev: float = .00018, area_nm2: float = 40000., workers: int = 1,
                           quadrature_order: int = 8, limit: int | None = None,
                           allow_small_t_fallback: bool = False, work_path: str = '.',
                           output_dir_name: str = 'nmto_cpr', timeout_s: int = 86400) -> dict:
    """Compute matched full/first-order Nambu-BdG or frozen CPR from one transport dataset.

    Parameters
    ----------
    sns_root : Path
        Built SNS installation providing nmtoies and nmtotrans_v2.
    transport_dir : Path
        One calculation containing open/geometry.*, five energy operators and adaptive/DATASET.json.
        Frozen and energy-dependent curves are always sourced from this same directory.
    model : str
        full uses five-point continuation with a linear high-frequency tail;
        firstorder uses Q(0)-i omega S; frozen uses Beenakker channels alone.
    gap_ev : float
        Positive superconducting gap in eV.
    area_nm2 : float
        Positive junction area in square nanometres.
    workers : int
        Worker processes; values above one require Linux fork.
    quadrature_order : int
        Gauss-Legendre order per frequency segment. Converge this separately for production.
    limit : int, optional
        Limit sampled k pairs for a smoke test; results are explicitly marked partial.
    allow_small_t_fallback : bool
        Permit missing S.dat only for T <= 0.0015, using the reference small-T approximation.
    work_path : str
        Output parent on executing host.
    output_dir_name : str
        New result directory name.
    timeout_s : int
        Worker timeout.
    """
    bundle, source = path(sns_root), path(transport_dir)
    if model not in ('full', 'firstorder', 'frozen'):
        raise ValueError('model must be full, firstorder or frozen')
    for value, name in ((gap_ev, 'gap_ev'), (area_nm2, 'area_nm2'), (workers, 'workers'), (quadrature_order, 'quadrature_order')):
        positive(value, name)
    if limit is not None:
        positive(limit, 'limit')
    require(source, 'open/geometry.json', 'adaptive/DATASET.json')
    if model != 'frozen':
        require(source, 'open/geometry.npz', *(f'open/E_{e:+.4f}_eV/operators.npz' for e in [-.0018, -.0002, 0., .0002, .0018]))
    dest = new_output(work_path, output_dir_name, [source, bundle])
    config = dict(transport_dir=str(source), model=model, gap_ev=gap_ev, area_nm2=area_nm2,
                  workers=workers, quadrature_order=quadrature_order, limit=limit,
                  allow_small_t_fallback=allow_small_t_fallback, output=str(dest))
    record = worker('supercurrent', config, dest, timeout_s, bundle)
    require(dest, 'cpr.dat', 'summary.json')
    summary = json.loads((dest / 'summary.json').read_text())
    return dict(status='partial' if summary['partial'] else 'succeeded', output_path=dest,
                cpr_file=dest / 'cpr.dat', report_path=dest / 'summary.json', **record)


def nmto_split_cpr(input_file: Path, work_path: str = '.', output_dir_name: str = 'nmto_cpr_split') -> dict:
    """Split the reference five-column CPR into dependent/frozen curves and report sampled peaks.

    Parameters
    ----------
    input_file : Path
        Five-column phase, dependent dimensionless I, frozen dimensionless I, dependent nA, frozen nA.
    work_path : str
        Output parent.
    output_dir_name : str
        New result directory name.
    """
    import numpy as np
    source = path(input_file)
    values = np.loadtxt(source, ndmin=2)
    if values.shape[1] != 5 or len(values) < 2 or not np.isfinite(values).all() or not (np.diff(values[:, 0]) > 0).all():
        raise ValueError('CPR must contain five finite columns and increasing phases')
    dest = new_output(work_path, output_dir_name, [source])
    files, peaks = {}, {}
    for label, columns in (('energy_dependent', [0, 1, 3]), ('frozen', [0, 2, 4])):
        file = dest / f'cpr_{label}.dat'
        curve = values[:, columns]
        np.savetxt(file, curve, header='phase_rad I_hbar_over_eDelta I_nA')
        index = int(np.argmax(abs(curve[:, 2])))
        peaks[label] = {'sampled_Ic_nA': float(abs(curve[index, 2])), 'phase_rad': float(curve[index, 0])}
        files[label] = file
    report = save(dest / 'summary.json', {'source_sha256': digest(source), 'peaks': peaks,
                                         'note': 'Peaks are sampled on the supplied phase grid, not assumed to occur at pi/2.'})
    return dict(status='succeeded', output_path=dest, output_files=files, report_path=report)
