"""
nmto_negf.py — NEGF construction of the energy-dependent scattering matrix
from the KMAT file produced by the modified NMTO-47.1c.

Pipeline
--------
1. read KMAT (nmto_kmat.read_kmat)
2. Fourier transform k -> R, per ENU energy              [ft_all_energies]
3. build lead principal layers  A00=z O00-H00, B01       [Lead]
4. surface Green function (Sancho-Rubio)                 [Lead.surface_gf]
5. self-energies Sigma_L/R(E)                            [Lead.self_energy]
6. device G^r, Gamma, Fisher-Lee S-matrix, T(E)          [negf_transmission]
7. DOS with the (1-dH/dE) spectral weight                [dos_o_weighted]

Conventions
-----------
* Energies in Ry on the NMTO ENU scale (same zero as BNDS eigenvalues).
* k-points fractional (units of 2*pi/alat), R vectors integer lattice
  coordinates; Bloch phase exp(2 pi i k.R).
* All H/O quantities are the *energy-dependent* resolvent-form pair
      O(k,E) = Kdot(k,E),  H(k,E) = E O(k,E) - K(k,E)
  so that G^r = [z O - H - Sigma]^{-1} = [K - Sigma]^{-1} (up to i*eta*O).
* Only numpy is required.
"""

import numpy as np
from .nmto_kmat import hermitize, sqrt_psd, geigh


# ----------------------------------------------------------------------
# 1. Fourier transform k -> R (per energy)
# ----------------------------------------------------------------------

def _axis_grid(kfrac):
    """Number of mesh points and symmetric integer R range along one axis."""
    u = np.unique(np.round(kfrac, 8))
    nk = len(u)
    if nk % 2 == 0:
        r = np.arange(-nk // 2, nk // 2)
    else:
        r = np.arange(-(nk - 1) // 2, (nk - 1) // 2 + 1)
    return nk, r


def ft_to_realspace(Mk, bk, wtkp):
    """Fourier transform a k-dependent matrix field to real space.

    Mk   : (nkp, n, n) complex  — e.g. K(k,E) at one energy
    bk   : (3, nkp) fractional k coordinates (uniform full-BZ mesh)
    wtkp : (nkp,) k weights (uniform mesh: all equal)
    Returns (Rlist, Mr): Rlist (nR,3) int, Mr (nR,n,n) complex with
        M(R) = sum_k w_k exp(-2 pi i k.R) M(k),  sum_k w_k = 1.
    """
    nkp, n, _ = Mk.shape
    nx, rx = _axis_grid(bk[0])
    ny, ry = _axis_grid(bk[1])
    nz, rz = _axis_grid(bk[2])
    if nx * ny * nz != nkp:
        raise ValueError('k mesh is not a full uniform grid: '
                         'nx*ny*nz=%d != nkp=%d' % (nx * ny * nz, nkp))
    w = wtkp / wtkp.sum()
    Rlist = np.array([(i, j, k) for i in rx for j in ry for k in rz], dtype=int)
    Mr = np.zeros((len(Rlist), n, n), dtype=np.complex128)
    phase_arg = 2.0j * np.pi * (bk.T @ Rlist.T)          # (nkp, nR)
    for ir in range(len(Rlist)):
        Mr[ir] = np.tensordot(w * np.exp(-phase_arg[:, ir]), Mk, axes=(0, 0))
    return Rlist, Mr


def ft_all_energies(d, isp=0):
    """Real-space K(R,E) and Kdot(R,E) for all ENU energies.

    d    : KmatData from nmto_kmat.read_kmat
    isp  : spin index (0-based)
    Returns (Rlist, K_R, Kd_R) with shapes (nR,3), (nE,nR,n,n), (nE,nR,n,n).
    """
    K_list, Kd_list, Rlist = [], [], None
    for ie in range(d.nenu):
        Rl, Kr = ft_to_realspace(d.K[isp, :, ie], d.bk, d.wtkp)
        Rl, Kdr = ft_to_realspace(d.Kdot[isp, :, ie], d.bk, d.wtkp)
        Rlist = Rl
        K_list.append(Kr)
        Kd_list.append(Kdr)
    return Rlist, np.array(K_list), np.array(Kd_list)


# ----------------------------------------------------------------------
# 2. Lead: principal-layer matrices, surface GF, self-energy
# ----------------------------------------------------------------------

class Lead(object):
    """Semi-infinite lead built from real-space K(R,E), Kdot(R,E).

    K_R  : (nE, nR, n, n) complex — real-space K per ENU energy
    Kd_R : (nE, nR, n, n) complex — real-space Kdot per ENU energy
    enu  : (nE,) ENU mesh (Ry)
    axis : transport direction, one of the 3 lattice axes (0,1,2);
           one principal layer = one primitive cell along that axis.

    Off-mesh energies are obtained by local cubic Lagrange interpolation
    of the real-space K(R,E), Kdot(R,E) over the ENU mesh.
    """

    def __init__(self, Rlist, K_R, Kd_R, enu, axis=2):
        self.enu = np.asarray(enu, dtype=float)
        self.axis = axis
        self.nE = len(self.enu)
        self.n = K_R.shape[-1]
        sel0 = (Rlist[:, axis] == 0)
        sel1 = (Rlist[:, axis] == 1)
        if not sel0.any() or not sel1.any():
            raise ValueError('R grid has no layer 0 or +1 along axis %d' % axis)
        self._K00 = np.einsum('r,ernN->enN', sel0.astype(float), K_R)
        self._K01 = np.einsum('r,ernN->enN', sel1.astype(float), K_R)
        self._O00 = np.einsum('r,ernN->enN', sel0.astype(float), Kd_R)
        self._O01 = np.einsum('r,ernN->enN', sel1.astype(float), Kd_R)

    # -- interpolation over the ENU mesh --------------------------------
    def _interp(self, arrE, E):
        """Local cubic Lagrange interpolation of arrE (nE, ...) at energy E."""
        x = self.enu
        n = len(x)
        if n < 4:                              # few ENU points: linear fallback
            j = int(np.clip(np.searchsorted(x, E), 1, n - 1))
            t = (E - x[j - 1]) / (x[j] - x[j - 1])
            return arrE[j - 1] * (1.0 - t) + arrE[j] * t
        if E <= x[0]:
            i0 = 0
        elif E >= x[-1]:
            i0 = n - 4
        else:
            i0 = int(np.clip(np.searchsorted(x, E) - 2, 0, n - 4))
        idx = np.arange(i0, i0 + 4)
        out = np.zeros_like(arrE[0])
        for a in idx:
            L = 1.0
            for b in idx:
                if a != b:
                    L *= (E - x[b]) / (x[a] - x[b])
            out = out + L * arrE[a]
        return out

    def blocks(self, E, eta=0.0):
        """Principal-layer matrices in resolvent form at energy E.

        Returns (A00, B01, O00):
            A00 = z O00 - H00 = K00 + i eta O00
            B01 = z O01 - H01 = K01 + i eta O01     (z = E + i eta)
        """
        K00 = hermitize(self._interp(self._K00, E))
        K01 = self._interp(self._K01, E)
        O00 = hermitize(self._interp(self._O00, E))
        O01 = self._interp(self._O01, E)
        z = complex(E, eta)
        A00 = z * O00 - (E * O00 - K00)
        B01 = z * O01 - (E * O01 - K01)
        return A00, B01, O00

    # -- Sancho-Rubio surface Green function ----------------------------
    def surface_gf(self, E, eta=1e-5, side='right', tol=1e-12, maxit=200):
        """Retarded surface GF of the semi-infinite lead at energy E.

        Solves  g = [A00 - B^dagger g B]^{-1}  with B = B01 for the right
        lead (semi-infinite in +axis) and B = B01^dagger for the left.
        Standard Sancho-Rubio doubling with the spectral parameter explicit:
        eps0 = E*I - A00 plays the role of the on-site block."""
        A00, B01, _ = self.blocks(E, eta)
        B = B01 if side == 'right' else B01.conj().T
        eyeE = np.eye(self.n) * complex(E, 0.0)
        eps = eyeE - A00
        eps_s = eyeE - A00
        alpha = B.copy()
        beta = B.conj().T.copy()
        for _ in range(maxit):
            g = np.linalg.inv(eyeE - eps)
            agb = alpha @ g @ beta
            bga = beta @ g @ alpha
            eps_s = eps_s + agb
            eps = eps + agb + bga
            alpha = alpha @ g @ alpha
            beta = beta @ g @ beta
            if max(np.abs(alpha).max(), np.abs(beta).max()) < tol:
                break
        return np.linalg.inv(eyeE - eps_s)

    def self_energy(self, E, eta=1e-5, side='right', coupling=None):
        """Self-energy Sigma = tau g_s tau^dagger (and g_s).

        coupling: device->lead block z O_dl - H_dl at this E.
        Default: the lead's own B01 (clean contact)."""
        _, B01, _ = self.blocks(E, eta)
        g = self.surface_gf(E, eta, side)
        if coupling is None:
            coupling = B01 if side == 'right' else B01.conj().T
        return coupling @ g @ coupling.conj().T, g


# ----------------------------------------------------------------------
# 3. Device Green function, transmission, S-matrix, DOS
# ----------------------------------------------------------------------

def gamma_of(Sigma):
    """Broadening matrix Gamma = i (Sigma - Sigma^dagger)."""
    return 1.0j * (Sigma - Sigma.conj().T)


def negf_transmission(A_dev, SigmaL, SigmaR, blocksL, blocksR):
    """Fisher-Lee transmission and S-matrix for a two-terminal device.

    A_dev   : (ndev, ndev)  z O_dev - H_dev at this energy
    SigmaL/R: (ndev, ndev)  self-energies (nonzero only on contact layers)
    blocksL : (i0, n0) index range of the left-contact block in A_dev
    blocksR : (i1, n1) same for the right contact
    Returns dict with T, S, Gr, GammaL, GammaR.
    """
    Gr = np.linalg.inv(A_dev - SigmaL - SigmaR)
    GL = gamma_of(SigmaL)
    GR = gamma_of(SigmaR)
    i0, n0 = blocksL
    i1, n1 = blocksR
    G00 = Gr[i0:i0 + n0, i0:i0 + n0]
    G11 = Gr[i1:i1 + n1, i1:i1 + n1]
    G01 = Gr[i0:i0 + n0, i1:i1 + n1]
    G10 = Gr[i1:i1 + n1, i0:i0 + n0]
    sL, _ = sqrt_psd(GL[i0:i0 + n0, i0:i0 + n0])
    sR, _ = sqrt_psd(GR[i1:i1 + n1, i1:i1 + n1])
    SLL = np.eye(n0) - 1.0j * sL @ G00 @ sL
    SRR = np.eye(n1) - 1.0j * sR @ G11 @ sR
    SLR = -1.0j * sL @ G01 @ sR
    SRL = -1.0j * sR @ G10 @ sL
    S = np.zeros((n0 + n1, n0 + n1), dtype=np.complex128)
    S[:n0, :n0] = SLL
    S[:n0, n0:] = SLR
    S[n0:, :n0] = SRL
    S[n0:, n0:] = SRR
    T = float(np.real(np.trace(SLR.conj().T @ SLR)))
    return {'T': T, 'S': S, 'Gr': Gr, 'GammaL': GL, 'GammaR': GR}


def dos_o_weighted(A_dev, O_dev):
    """Device DOS with the energy-dependent spectral weight:
    rho(E) = -(1/pi) Im Tr[O_dev G^r],  G^r = A_dev^{-1}."""
    Gr = np.linalg.inv(A_dev)
    return -np.imag(np.trace(O_dev @ Gr)) / np.pi


def check_unitarity(S):
    """max |S^H S - 1| — must vanish for a consistent S-matrix."""
    n = S.shape[0]
    return float(np.abs(S.conj().T @ S - np.eye(n)).max())


# ----------------------------------------------------------------------
# 4. Clean two-terminal wire: device = N lead layers
# ----------------------------------------------------------------------

def clean_wire_A(Rlist, K_R, Kd_R, enu, E, nlayer, axis=2, eta=0.0):
    """Block-tridiagonal A_dev = z O_dev - H_dev for a clean wire of
    `nlayer` principal layers.  Returns (A_dev, O_dev).

    eta is the *device* broadening; for transmission it should be 0 —
    the retarded prescription belongs to the lead self-energies."""
    lead = Lead(Rlist, K_R, Kd_R, enu, axis)
    A00, B01, O00 = lead.blocks(E, eta)
    n = lead.n
    ndev = n * nlayer
    A = np.zeros((ndev, ndev), dtype=np.complex128)
    O = np.zeros((ndev, ndev), dtype=np.complex128)
    for l in range(nlayer):
        s = slice(l * n, (l + 1) * n)
        A[s, s] = A00
        O[s, s] = O00
        if l + 1 < nlayer:
            t = slice((l + 1) * n, (l + 2) * n)
            A[s, t] = B01
            A[t, s] = B01.conj().T
    return A, O


def clean_wire_transmission(Rlist, K_R, Kd_R, enu, E, nlayer=6, axis=2,
                            eta_dev=0.0, eta_lead=1e-6):
    """T(E) and S(E) of a clean wire attached to two semi-infinite leads.

    eta_dev : device broadening (keep 0 for a coherent wire)
    eta_lead: lead broadening used inside the surface-GF iteration"""
    lead = Lead(Rlist, K_R, Kd_R, enu, axis)
    A, O = clean_wire_A(Rlist, K_R, Kd_R, enu, E, nlayer, axis, eta_dev)
    n = lead.n
    ndev = n * nlayer
    SigL = np.zeros((ndev, ndev), dtype=np.complex128)
    SigR = np.zeros((ndev, ndev), dtype=np.complex128)
    sL, _ = lead.self_energy(E, eta_lead, side='left')
    sR, _ = lead.self_energy(E, eta_lead, side='right')
    SigL[:n, :n] = sL
    SigR[-n:, -n:] = sR
    out = negf_transmission(A, SigL, SigR, (0, n), (ndev - n, n))
    out['A_dev'] = A
    out['O_dev'] = O
    return out


# ----------------------------------------------------------------------
# 5. Lead channel count at energy E (for the clean-wire T quantization check)
# ----------------------------------------------------------------------

def lead_bands_at_E(Rlist, K_R, Kd_R, enu, E, axis=2, nk_scan=4001):
    """Real k solutions of det K(k,E)=0 along the transport axis
    (transverse k = 0) and their right/left moving character.

    Returns (n_right, n_left, roots).  roots are the k values (fractional).
    """
    lead = Lead(Rlist, K_R, Kd_R, enu, axis)
    n = lead.n
    K00 = lead._interp(lead._K00, E)
    K01 = lead._interp(lead._K01, E)
    O00 = lead._interp(lead._O00, E)
    O01 = lead._interp(lead._O01, E)
    ks = np.linspace(-0.5, 0.5, nk_scan, endpoint=False)
    phase = np.exp(2.0j * np.pi * ks)
    det = np.empty(nk_scan)
    for i, p in enumerate(phase):
        M = K00 + p * K01 + p.conjugate() * K01.conj().T
        dd = np.linalg.det(M)
        det[i] = np.sign(dd.real) * np.abs(dd) ** (1.0 / n) if dd.real != 0 else 0.0
    roots = []
    for i in range(nk_scan - 1):
        if det[i] == 0.0 or det[i] * det[i + 1] < 0.0:
            roots.append(0.5 * (ks[i] + ks[i + 1]))
    n_right = 0
    n_left = 0
    for kr in roots:
        p = np.exp(2.0j * np.pi * kr)
        Kk = K00 + p * K01 + p.conjugate() * K01.conj().T
        Ok = O00 + p * O01 + p.conjugate() * O01.conj().T
        try:
            w, U = geigh(hermitize(E * Ok - Kk), hermitize(Ok))
        except np.linalg.LinAlgError:
            continue
        dp = 2.0j * np.pi * p
        dK = dp * K01 + dp.conjugate() * K01.conj().T
        # d/dk [e^{i2 pi k} K01 + e^{-i2 pi k} K01^H]
        # H = E O - K  =>  dH/dk - E dO/dk = -dK/dk ; v = u^H(-dK/dk)u
        for ib in range(n):
            if abs(w[ib] - E) < 5e-3:
                u = U[:, ib]
                v = -np.real(u.conj() @ dK @ u)
                if v > 0:
                    n_right += 1
                elif v < 0:
                    n_left += 1
    return n_right, n_left, roots
