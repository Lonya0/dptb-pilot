"""Adapted from the supplied full energy-dependent CPR reference.

See ../PROVENANCE.json. The Schur/BCS/Woodbury numerical expressions are
retained; input/output, process management and dataset validation are explicit.
"""
from pathlib import Path
import json
import numpy as np
from .basis import RY, herm
from .causal_low_energy import reduce_pencil, mm, adj
from .exact_bcs_embedding import electrode_sigma

ENERGIES_EV = [-.0018, -.0002, 0., .0002, .0018]
ENERGY_DIRS = {e: f'E_{e:+.4f}_eV' for e in ENERGIES_EV}
ENERGIES_RY = [e / RY for e in ENERGIES_EV]
E_MAX_RY = ENERGIES_RY[-1]
ROOT = None
SCATTERING_ROOT = None
MODEL = 'full'
GAP_RY = .00018 / RY
QUADRATURE_ORDER = 8
PHASE = np.linspace(0, np.pi, 65)
ALLOW_SMALL_T_FALLBACK = False

class FullEnergyOps:
    def __init__(self):
        from nmtotrans_v2.heterogeneous import prepare_bloch, prepare_lead_from_directed
        with np.load(ROOT / 'geometry.npz') as z:
            self.g = {k: z[k] for k in z.files}
        self.meta = json.loads((ROOT / 'geometry.json').read_text())
        self.basis = self.g['basis']
        self.period = self.g['period']
        self.reach = int(np.ceil(self.meta['radius_bohr'] / np.linalg.norm(self.period)))
        self.buffer = self.reach + 2
        extent = self.buffer + 2
        extra = 2 * self.reach + 1
        self.lead_geo = []
        for side in ('left', 'right'):
            cell = self.g[side + '_atomic_cell']
            offsets = np.arange(-extent - extra, extent + extra + 1)
            positions = np.concatenate([cell + c * self.period for c in offsets])
            sites = np.flatnonzero(np.repeat(offsets, len(cell)) == 0)
            self.lead_geo.append((side, positions, sites))
        self.data = []
        for energy in ENERGIES_EV:
            with np.load(ROOT / ENERGY_DIRS[energy] / 'operators.npz') as z:
                middle = prepare_bloch(z['middle_q'][:, :9, :9], z['middle_heads'],
                                       z['middle_tails'], z['middle_translations'],
                                       self.basis, self.g['active'])
                leads = []
                for side, pos, sites in self.lead_geo:
                    leads.append(prepare_lead_from_directed(
                        z[side + '_q'][:, :9, :9], z[side + '_dq'][:, :9, :9],
                        z[side + '_heads'], z[side + '_tails'],
                        z[side + '_translations'], self.basis, pos, sites, self.period))
            self.data.append((middle, leads))
        self.reciprocal = 2 * np.pi * np.linalg.inv(self.basis[:2]).T

    def matrices(self, frac):
        from nmtotrans_v2.multisite_connection import connect
        k = self.reciprocal @ np.asarray(frac)
        values = []
        for middle, lead_ops in self.data:
            leads = [x(k) for x in lead_ops]
            raw = middle(k)
            connected, _ = connect(raw, *leads, 81, self.buffer, self.buffer, transition=2)
            values.append((connected, leads, raw))
        return values


def lagrange_interp(z, xs, ys):
    out = np.zeros_like(ys[0], dtype=complex)
    for j, xj in enumerate(xs):
        num = 1.0 + 0j
        den = 1.0 + 0j
        for m, xm in enumerate(xs):
            if m != j:
                num *= (z - xm)
                den *= (xj - xm)
        out = out + (num / den) * ys[j]
    return out


def full_derivatives_lowrank(Qiw, Qiw_hole, left, right, omega, gap, pair_contact=0.5,
                             relative_tolerance=1e-14):
    """π/2 的 I, dI/dφ, d²I/dφ²；器件用完整能量依赖 Q(iω)。"""
    dl, dr = len(left.k0), len(right.k0)
    nb = dl + dr
    qe = -Qiw
    qh = Qiw_hole
    n = qe.shape[0]
    if n > nb:
        qe = qe[:nb, :nb] - mm(qe[:nb, nb:], np.linalg.solve(qe[nb:, nb:], qe[nb:, :nb]))
        qh = qh[:nb, :nb] - mm(qh[:nb, nb:], np.linalg.solve(qh[nb:, nb:], qh[nb:, :nb]))
    kl = np.block([[qe[:dl, :dl], np.zeros((dl, dl))], [np.zeros((dl, dl)), qh[:dl, :dl]]])
    kr = np.block([[qe[dl:, dl:], np.zeros((dr, dr))], [np.zeros((dr, dr)), qh[dl:, dl:]]])
    kl -= electrode_sigma(omega, gap, left, 'left', pair_contact)
    kr -= electrode_sigma(omega, gap, right, 'right', pair_contact)
    gl = np.linalg.solve(kl, np.eye(2 * dl))
    ee = mm(mm(qe[dl:, :dl], gl[:dl, :dl]), qe[:dl, dl:])
    eh = mm(mm(qe[dl:, :dl], gl[:dl, dl:]), qh[:dl, dl:])
    he = mm(mm(qh[dl:, :dl], gl[dl:, :dl]), qe[:dl, dl:])
    hh = mm(mm(qh[dl:, :dl], gl[dl:, dl:]), qh[:dl, dl:])
    kr[:dr, :dr] -= ee
    kr[dr:, dr:] -= hh
    factors = []
    for cross in [eh, he]:
        u, sv, vh = np.linalg.svd(cross, full_matrices=False)
        keep = sv > relative_tolerance * sv[0]
        factors.append((u[:, keep] * sv[keep][None, :], vh[keep]))
    re, rh = len(factors[0][1]), len(factors[1][1])
    rank = re + rh
    ff = np.zeros((2 * dr, rank), complex)
    rr = np.zeros((rank, 2 * dr), complex)
    ff[:dr, :re] = factors[0][0]
    ff[dr:, re:] = factors[1][0]
    rr[:re, dr:] = -1j * factors[0][1]
    rr[re:, :dr] = 1j * factors[1][1]
    solved = np.linalg.solve(kr, ff)
    d = np.eye(rank) - mm(rr, solved)
    r1 = rr.copy()
    r1[:re] *= -1j
    r1[re:] *= 1j
    d1 = -mm(r1, solved)
    d2 = mm(rr, solved)
    values = np.linalg.solve(d, np.concatenate([d1, d2], axis=1))
    a, b = np.split(values, 2, axis=1)
    a2 = mm(a, a)
    c1 = np.trace(a)
    return np.array([c1.real,
                     (np.trace(b) - np.trace(a2)).real,
                     (-c1 - 3 * np.trace(mm(a, b)) + 2 * np.trace(mm(a2, a))).real])


def full_harmonics(Qfunc, left, right, order=8, gap=None, pair_contact=0.5):
    gap = GAP_RY if gap is None else gap
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = np.array([0, .01, .1, 1, 10, 100]) * gap
    freq, quad = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        freq.extend((nodes + 1) * (hi - lo) / 2 + lo)
        quad.extend(weights * (hi - lo) / 2)
    t = (nodes + 1) / 2
    freq.extend(edges[-1] / (1 - t))
    quad.extend(weights * edges[-1] / (2 * (1 - t) ** 2))
    value = np.zeros(3)
    for omega, weight in zip(freq, quad):
        Qiw, Qiw_hole = Qfunc(omega)
        value += weight * full_derivatives_lowrank(Qiw, Qiw_hole, left, right, omega, gap, pair_contact)
    deriv = -2 * value / (np.pi * gap)
    j0, j1, j2 = deriv
    coeff = np.array([(9 * j0 + j2) / 8, -j1 / 2, (j0 + j2) / 8])
    return coeff


def frozen_from_sdat(record):
    sdat = SCATTERING_ROOT / record['key'] / 'S.dat'
    try:
        raw = np.loadtxt(sdat, skiprows=1, ndmin=2)
        scat = raw[:, ::2] + 1j * raw[:, 1::2]
        li, lo, ri, ro = record['counts']
        tau = np.linalg.svd(scat[lo:lo + ro, :li], compute_uv=False) ** 2
        frozen = np.sum(.25 * tau[:, None] * np.sin(PHASE)[None, :] /
                        np.sqrt(1 - tau[:, None] * np.sin(PHASE / 2)[None, :] ** 2), axis=0)
    except FileNotFoundError:
        if not ALLOW_SMALL_T_FALLBACK or not 0 <= record['T'] <= .0015:
            raise
        # parent 粗网格点(S_nk16 命名,S.dat 在集群缺失): T<1.5e-3, 小τ近似
        frozen = .25 * record['T'] * np.sin(PHASE)
    return frozen


def make_Qfunc(q0, s, Q_eff_pts):
    def Qfunc(omega):
        if MODEL == 'full' and omega <= E_MAX_RY:
            Qiw = lagrange_interp(1j * omega, ENERGIES_RY, Q_eff_pts)
            return Qiw, Qiw.conj().T
        else:
            return q0 - 1j * omega * s, q0 + 1j * omega * s
    return Qfunc


def solve_record(record):
    frac = record['fractional_k']
    values = OPS.matrices(frac)
    qs = [v[0] for v in values]
    left, right = values[2][1]
    dl, dr = len(left.k0), len(right.k0)
    delta = 0.0002 / RY
    S = herm((qs[1] - qs[3]) / (2 * delta))
    q0 = qs[2]
    h, s, trans, meta = reduce_pencil(q0, S, dl, dr, cutoff=1.)
    Q_eff_pts = [herm(mm(adj(trans), mm(qE, trans))) for qE in qs]
    Qfunc = make_Qfunc(h, s, Q_eff_pts)
    coeff = full_harmonics(Qfunc, left, right, order=QUADRATURE_ORDER)
    frozen = frozen_from_sdat(record)
    return coeff, frozen


OPS = None


def init():
    global OPS
    OPS = FullEnergyOps()


def worker(record):
    return solve_record(record)
