"""Isolated workers: native libraries and BLAS never load in the plugin host."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from dptb_pilot.tools.modules.nmto.common import digest, inside, save


def open_scf(config):
    from nmtoies.multisite import read_multisite_case
    from nmtoies.multisite_scf import run_multisite

    case = Path(config['case_dir'])
    read_multisite_case(case / 'scf')
    result = run_multisite(case / 'scf', cold=not config['restart'],
                           restart=config['restart'], max_rounds=config['max_rounds'])
    save(case / 'nmto-open-scf.json', result)
    if result.get('converged') is not True:
        raise RuntimeError('NMTOIES reached its limit without convergence')


def negf(config):
    import numpy as np

    source = Path(__file__).parent / 'engines'
    from dptb_pilot.tools.modules.nmto.engines.nmto_kmat import read_kmat
    from dptb_pilot.tools.modules.nmto.engines.nmto_negf import (ft_all_energies, clean_wire_transmission, check_unitarity,
                           clean_wire_A, dos_o_weighted, lead_bands_at_E)

    data = read_kmat(config['kmat_file'])
    r, k, kd = ft_all_energies(data, isp=config['isp'])
    # The reference Lead only retains R_axis=0,+/-1. Never silently truncate.
    long_range = np.abs(r[:, config['axis']]) > 1
    for array in (k, kd):
        if long_range.any() and np.max(abs(array[:, long_range])) > 1e-8 * max(1., np.max(abs(array))):
            raise ValueError('Long-range axial hopping requires a larger principal layer')
    rows, scattering = [], {}
    for i, energy in enumerate(config['energies_ry']):
        result = clean_wire_transmission(r, k, kd, data.enu, energy, nlayer=config['layers'],
                                         axis=config['axis'], eta_dev=0., eta_lead=config['eta_lead'])
        unitarity = float(check_unitarity(result['S']))
        nr, _, _ = lead_bands_at_E(r, k, kd, data.enu, energy, axis=config['axis'])
        matrix, overlap = clean_wire_A(r, k, kd, data.enu, energy, config['layers'], config['axis'], config['eta_lead'])
        dos = float(dos_o_weighted(matrix, overlap))
        row = [energy, float(result['T']), unitarity, nr, dos]
        if not np.isfinite(row).all() or unitarity > config['unitarity_tolerance'] or abs(row[1] - nr) > .01:
            raise ValueError(f'Clean-wire channel/unitarity validation failed: {row}')
        rows.append(row)
        scattering[f'S_{i}'] = result['S']
    output = Path(config['output'])
    np.savetxt(output / 'transmission.dat', rows, header='E_Ry T unitarity N_channels DOS_per_Ry')
    np.savez_compressed(output / 'scattering.npz', energies_ry=config['energies_ry'], **scattering)
    save(output / 'summary.json', dict(scope='clean wire, transverse Gamma, one primitive cell per principal layer',
         kmat_sha256=digest(Path(config['kmat_file'])), units={'energy': 'Ry', 'DOS': '1/Ry'},
         reference_hashes={f.name: digest(f) for f in [source / 'nmto_kmat.py', source / 'nmto_negf.py']},
         max_unitarity=max(row[2] for row in rows), energy_count=len(rows),
         convention='O=dK/dE, H=E*O-K; device eta=0; DOS uses a finite eta'))


def read_dataset(source: Path, allow_partial: bool):
    """Validate weights and reciprocal partner mapping before expensive work."""
    import numpy as np

    dataset = json.loads((source / 'adaptive/DATASET.json').read_text())
    if dataset.get('converged') is not True and not allow_partial:
        raise ValueError('Adaptive dataset is not converged')
    # A relocated self-contained dataset may retain an old absolute prefix;
    # paths below are always rebased inside the supplied transport directory.
    records = dataset.get('records', [])
    if not records:
        raise ValueError('Dataset has no records')
    weights = [record['weight'] for record in records]
    if not all(math.isfinite(w) and w > 0 for w in weights) or not math.isclose(sum(weights), 1., abs_tol=1e-10):
        raise ValueError('Dataset weights must be positive and sum to one')
    selected = []
    keys = set()
    for i, record in enumerate(records):
        key = record['key']
        if not isinstance(key, str) or '/' in key or '\\' in key or key in ('', '.', '..') or key in keys:
            raise ValueError('Invalid or duplicate dataset key')
        keys.add(key)
        j = record['partner_index']
        if type(j) is not int or not 0 <= j < len(records) or records[j]['partner_index'] != i:
            raise ValueError('Invalid reciprocal partner mapping')
        counts = record['counts']
        if len(counts) != 4 or any(type(v) is not int or v < 0 for v in counts):
            raise ValueError('Invalid channel counts')
        if not math.isfinite(record['T']) or record['T'] < 0:
            raise ValueError('Invalid transmission')
        frac = np.asarray(record['fractional_k'], float)
        partner = np.asarray(records[j]['fractional_k'], float)
        if frac.shape != (2,) or partner.shape != (2,) or not np.isfinite(frac).all():
            raise ValueError('Invalid fractional k point')
        if not np.allclose(frac + partner, np.rint(frac + partner), atol=1e-9, rtol=0):
            raise ValueError('Partner k points are not opposites modulo reciprocal lattice')
        if not math.isclose(record['T'], records[j]['T'], rel_tol=1e-5, abs_tol=1e-9):
            raise ValueError('Partner transmissions disagree; cannot reduce to k pairs')
        if i <= j:
            item = dict(record)
            item['pair_weight'] = weights[i] + (weights[j] if j != i else 0.)
            selected.append(item)
    return dataset, selected


def scattering_file(source: Path, record: dict) -> Path:
    """Rebase recorded paths but never read S from another calculation."""
    candidate = inside(source, Path('adaptive/E_+0.0000_eV') / record['key'] / 'S.dat')
    if candidate.is_file():
        return candidate
    original = str(record.get('directory', '')).replace('\\', '/')
    for component in ('/open/', '/adaptive/'):
        if component in original:
            relative = component.strip('/') + '/' + original.rsplit(component, 1)[1]
            return inside(source, Path(relative) / 'S.dat')
    return candidate


def frozen_curve(source: Path, record: dict, phases, fallback: bool):
    import numpy as np

    file = scattering_file(source, record)
    if not file.is_file():
        if not fallback or record['T'] > .0015:
            raise FileNotFoundError(file)
        return .25 * record['T'] * np.sin(phases), True
    raw = np.loadtxt(file, skiprows=1, ndmin=2)
    li, lo, ri, ro = record['counts']
    if raw.shape != (lo + ro, 2 * (li + ri)) or not np.isfinite(raw).all():
        raise ValueError('S.dat shape does not match channel counts')
    s = raw[:, ::2] + 1j * raw[:, 1::2]
    if lo + ro != li + ri or np.linalg.norm(s.conj().T @ s - np.eye(li + ri), ord=np.inf) > 1e-6:
        raise ValueError('S.dat is not unitary')
    tau = np.linalg.svd(s[lo:lo + ro, :li], compute_uv=False)**2
    if (tau > 1 + 1e-6).any() or not np.isclose(tau.sum(), record['T'], atol=1e-8, rtol=1e-5):
        raise ValueError('S.dat transmission disagrees with dataset')
    tau = np.clip(tau, 0., 1.)
    numerator = .25 * tau[:, None] * np.sin(phases)
    denominator = np.sqrt(np.maximum(0, 1 - tau[:, None] * np.sin(phases / 2)**2))
    # At phi=pi and perfect T, the T=0 formula has a one-sided cusp.
    curve = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1e-12)
    return curve.sum(axis=0), False


def supercurrent(config):
    import numpy as np

    source, output = Path(config['transport_dir']), Path(config['output'])
    dataset, selected = read_dataset(source, config['limit'] is not None)
    selected.sort(key=lambda r: r['pair_weight'] * r['T'], reverse=True)
    if config['limit'] is not None:
        selected = selected[:config['limit']]
    meta = json.loads((source / 'open/geometry.json').read_text())
    area = float(meta['area_A2'])
    if not math.isfinite(area) or area <= 0:
        raise ValueError('geometry area_A2 must be positive')
    phases = np.linspace(0., np.pi, 65)
    frozen = np.zeros_like(phases)
    fallback_count = 0
    for record in selected:
        curve, fallback = frozen_curve(source, record, phases, config['allow_small_t_fallback'])
        frozen += record['pair_weight'] * curve
        fallback_count += int(fallback)
    coeff = np.zeros(3)
    if config['model'] != 'frozen':
        from dptb_pilot.tools.modules.nmto.engines import supercurrent as engine
        engine.ROOT = source / 'open'
        engine.MODEL = config['model']
        engine.GAP_RY = config['gap_ev'] / engine.RY
        engine.QUADRATURE_ORDER = config['quadrature_order']
        # Frozen channels have already been validated above using the same root.
        engine.frozen_from_sdat = lambda _: None
        engine.OPS = engine.FullEnergyOps()
        if config['workers'] == 1:
            results = map(engine.worker, selected)
            for record, (value, _) in zip(selected, results):
                coeff += record['pair_weight'] * value
        else:
            import multiprocessing as mp
            if 'fork' not in mp.get_all_start_methods():
                raise ValueError('Multi-process reference CPR requires Linux fork; use workers=1 here')
            with mp.get_context('fork').Pool(config['workers']) as pool:
                for record, (value, _) in zip(selected, pool.imap(engine.worker, selected)):
                    coeff += record['pair_weight'] * value
        current = sum(c * np.sin((i + 1) * phases) for i, c in enumerate(coeff))
    else:
        current = frozen.copy()
    if not np.isfinite(current).all() or not np.isfinite(frozen).all():
        raise ValueError('Nonfinite CPR output')
    scale = (1.602176634e-19**2 * config['gap_ev'] / 1.0545718176461565e-34) * config['area_nm2'] / (area * .01) * 1e9
    np.savetxt(output / 'cpr.dat', np.column_stack([phases, current, frozen, current * scale, frozen * scale]),
               header='phase_rad I_dependent_hbar_over_eDelta I_frozen_hbar_over_eDelta I_dependent_nA I_frozen_nA')
    save(output / 'summary.json', dict(model=config['model'], partial=config['limit'] is not None,
         dataset_converged=dataset.get('converged') is True, dataset_sha256=digest(source / 'adaptive/DATASET.json'),
         geometry_sha256=digest(source / 'open/geometry.json'), sampled_pair_count=len(selected),
         included_weight=sum(r['pair_weight'] for r in selected), small_T_fallback_count=fallback_count,
         coefficients=coeff.tolist() if config['model'] != 'frozen' else None,
         sampled_Ic_nA=float(np.max(abs(current * scale))), sampled_frozen_Ic_nA=float(np.max(abs(frozen * scale))),
         parameters=config, limitations=['Three-harmonic reconstruction for full/firstorder; converge phase/frequency/k meshes.',
                                       'Reported currents use the supplied reference normalization.']))


if __name__ == '__main__':
    action, file = sys.argv[1:]
    actions = {'open_scf': open_scf, 'negf': negf, 'supercurrent': supercurrent}
    actions[action](json.loads(Path(file).read_text(encoding='utf-8')))
