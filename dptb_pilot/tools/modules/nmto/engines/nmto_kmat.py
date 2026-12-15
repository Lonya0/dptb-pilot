"""
nmto_kmat.py — Reader for the KMAT file produced by the modified NMTO-47.1c
(z-dumphk switch) and construction of the energy-dependent H(E), O(E), K(E).

Physics conventions
-------------------
The modified NMTO code dumps, for every spin (isp), k-point (ikp) and ENU
energy E_nu (Ry, same energy scale as the BNDS eigenvalues):

    K(k,E)    : downfolded secular matrix  K = S^beta + alpha_D
                (det K(k,E) = 0  <=>  E is a band energy at k)
    Kdot(k,E) : dK/dE = Sdot^beta + alpha_Ddot
    Hconst(k) : constant NMTO Hamiltonian (same matrix as used in DIAG)
    Oconst(k) : constant NMTO overlap

From K and Kdot the *energy-dependent* Hamiltonian and overlap in
resolvent form are defined exactly as

    O(k,E) = Kdot(k,E)
    H(k,E) = E * O(k,E) - K(k,E)

so that the retarded Green function is

    G^r(k,E) = [ E*O(k,E) - H(k,E) ]^{-1} = K(k,E)^{-1}

and the density of states carries the (1 - dH/dE) spectral weight through

    rho(E) = -(1/pi) Im Tr[ O(E) G^r(E) ].

KMAT binary layout (stream, little-endian, no record markers)
-------------------------------------------------------------
    8 bytes   magic 'KMATv1.0'
    8 int32   ldim, idim, nsp, nkp, nenu, nkx, nky, nkz
    3 float64 alat, vmtz, efermi
    nenu f64  enu(i)                (Ry)
    3*nkp f64 bk(1:3,ikp)           (units of 2*pi/alat, fractional)
    nkp  f64  wtkp(ikp)
    per (isp, ikp):
        2 int32  isp, ikp
        nenu x ( ldim*ldim complex128 K , ldim*ldim complex128 Kdot )
        ldim*ldim complex128 Hconst
        ldim*ldim complex128 Oconst
"""

import numpy as np


class KmatData(object):
    """Container for the content of a KMAT file."""

    def __init__(self):
        self.ldim = 0
        self.idim = 0
        self.lidim = 0      # full basis dimension = ldim + idim (v1.1)
        self.nsp = 0
        self.nkp = 0
        self.nenu = 0
        self.nkxyz = (0, 0, 0)
        self.alat = 0.0
        self.vmtz = 0.0
        self.efermi = 0.0
        self.enu = None      # (nenu,) float64, Ry
        self.bk = None       # (3, nkp) float64, fractional (2 pi/alat)
        self.wtkp = None     # (nkp,) float64
        self.K = None        # (nsp, nkp, nenu, ldim, ldim) complex128  (downfolded)
        self.Kdot = None     # (nsp, nkp, nenu, ldim, ldim) complex128
        self.Kfull = None    # (nsp, nkp, nenu, lidim, lidim) complex128 (unfolded, v1.1)
        self.Kdotfull = None # (nsp, nkp, nenu, lidim, lidim) complex128
        self.Hconst = None   # (nsp, nkp, ldim, ldim) complex128
        self.Oconst = None   # (nsp, nkp, ldim, ldim) complex128

    # ------------------------------------------------------------------
    def O_of_E(self, isp, ik, ie):
        """Energy-dependent overlap O(k,E) = Kdot(k,E)."""
        return self.Kdot[isp, ik, ie]

    def H_of_E(self, isp, ik, ie):
        """Energy-dependent Hamiltonian H(k,E) = E*O(k,E) - K(k,E)."""
        return self.enu[ie] * self.Kdot[isp, ik, ie] - self.K[isp, ik, ie]

    def G_of_E(self, isp, ik, ie, eta=0.0):
        """Retarded Green function G = [z O - H]^{-1} = [K + i eta O]^{-1}."""
        z = complex(self.enu[ie], eta)
        A = z * self.Kdot[isp, ik, ie] - (self.enu[ie] * self.Kdot[isp, ik, ie]
                                          - self.K[isp, ik, ie])
        return np.linalg.inv(A)


def read_kmat(path):
    """Read a KMAT file written by the modified NMTO code (stream access).

    Supports KMATv1.0 (downfolded K only) and KMATv1.1 (adds the full-basis
    unfolded K/Kdot of dimension lidim = ldim + idim, dumped before folding).
    """
    d = KmatData()
    with open(path, 'rb') as f:
        magic = f.read(8)
        if magic == b'KMATv1.0':
            version = 1
        elif magic == b'KMATv1.1':
            version = 2
        else:
            raise ValueError('bad magic in %s: %r (expected KMATv1.0/1.1)'
                             % (path, magic))
        if version == 1:
            hdr = np.frombuffer(f.read(8 * 4), dtype=np.int32)
            d.ldim, d.idim, d.nsp, d.nkp, d.nenu = (int(hdr[0]), int(hdr[1]),
                                                    int(hdr[2]), int(hdr[3]),
                                                    int(hdr[4]))
            d.nkxyz = (int(hdr[5]), int(hdr[6]), int(hdr[7]))
            d.lidim = d.ldim + d.idim
        else:
            hdr = np.frombuffer(f.read(9 * 4), dtype=np.int32)
            d.lidim, d.ldim, d.idim = (int(hdr[0]), int(hdr[1]), int(hdr[2]))
            d.nsp, d.nkp, d.nenu = (int(hdr[3]), int(hdr[4]), int(hdr[5]))
            d.nkxyz = (int(hdr[6]), int(hdr[7]), int(hdr[8]))
            if d.lidim != d.ldim + d.idim:
                raise ValueError('KMAT header mismatch: lidim=%d != ldim+idim=%d'
                                 % (d.lidim, d.ldim + d.idim))
        f3 = np.frombuffer(f.read(3 * 8), dtype=np.float64)
        d.alat, d.vmtz, d.efermi = float(f3[0]), float(f3[1]), float(f3[2])
        d.enu = np.frombuffer(f.read(d.nenu * 8), dtype=np.float64).copy()
        bk = np.frombuffer(f.read(3 * d.nkp * 8), dtype=np.float64)
        d.bk = bk.reshape((d.nkp, 3)).T.copy()          # Fortran: ((bk(i1,i2),i1=1,3),i2)
        d.wtkp = np.frombuffer(f.read(d.nkp * 8), dtype=np.float64).copy()

        l2 = d.ldim * d.ldim
        lf2 = d.lidim * d.lidim
        d.K = np.empty((d.nsp, d.nkp, d.nenu, d.ldim, d.ldim), dtype=np.complex128)
        d.Kdot = np.empty_like(d.K)
        d.Kfull = np.empty((d.nsp, d.nkp, d.nenu, d.lidim, d.lidim),
                           dtype=np.complex128)
        d.Kdotfull = np.empty_like(d.Kfull)
        d.Hconst = np.empty((d.nsp, d.nkp, d.ldim, d.ldim), dtype=np.complex128)
        d.Oconst = np.empty_like(d.Hconst)
        for isp in range(d.nsp):
            for ik in range(d.nkp):
                ii = np.frombuffer(f.read(2 * 4), dtype=np.int32)
                if int(ii[0]) != isp + 1 or int(ii[1]) != ik + 1:
                    raise ValueError('KMAT record mismatch at isp=%d ikp=%d '
                                     '(file says %d %d)' % (isp + 1, ik + 1,
                                                            ii[0], ii[1]))
                if version == 2:
                    # full-basis unfolded K, Kdot first
                    buflen = d.nenu * 2 * lf2
                    buf = np.frombuffer(f.read(buflen * 16), dtype=np.complex128)
                    pos = 0
                    for ie in range(d.nenu):
                        d.Kfull[isp, ik, ie] = buf[pos:pos + lf2].reshape(
                            (d.lidim, d.lidim), order='F'); pos += lf2
                        d.Kdotfull[isp, ik, ie] = buf[pos:pos + lf2].reshape(
                            (d.lidim, d.lidim), order='F'); pos += lf2
                else:
                    d.Kfull[isp, ik] = 0.0
                    d.Kdotfull[isp, ik] = 0.0
                # downfolded K, Kdot
                mat = d.nenu * 2 * l2 + 2 * l2
                buf = np.frombuffer(f.read(mat * 16), dtype=np.complex128)
                pos = 0
                for ie in range(d.nenu):
                    d.K[isp, ik, ie] = buf[pos:pos + l2].reshape(
                        (d.ldim, d.ldim), order='F'); pos += l2
                    d.Kdot[isp, ik, ie] = buf[pos:pos + l2].reshape(
                        (d.ldim, d.ldim), order='F'); pos += l2
                d.Hconst[isp, ik] = buf[pos:pos + l2].reshape(
                    (d.ldim, d.ldim), order='F'); pos += l2
                d.Oconst[isp, ik] = buf[pos:pos + l2].reshape(
                    (d.ldim, d.ldim), order='F'); pos += l2
    return d


# ----------------------------------------------------------------------
# Basic linear algebra helpers (numpy only, no scipy needed)
# ----------------------------------------------------------------------

def geigh(H, O):
    """Generalized Hermitian eigenproblem H u = e O u via Cholesky of O.

    Returns (eigenvalues ascending, eigenvectors as columns, normalized so
    that u^H O u = 1)."""
    L = np.linalg.cholesky(O)
    Linv = np.linalg.inv(L)
    M = Linv @ H @ Linv.conj().T
    M = 0.5 * (M + M.conj().T)
    w, v = np.linalg.eigh(M)
    U = Linv.conj().T @ v
    return w, U


def hermitize(A):
    """Force Hermiticity (kills interpolation/roundoff asymmetry)."""
    return 0.5 * (A + A.conj().T)


def sqrt_psd(Gamma, tol=1e-12):
    """Square root of a positive-semidefinite Hermitian matrix.

    Returns (sqrt, eigenvalues). Eigenvalues below -tol indicate a bug
    (Gamma must be psd); they are clipped to zero."""
    w, v = np.linalg.eigh(hermitize(Gamma))
    if w.min() < -tol:
        raise ValueError('Gamma not positive semidefinite: min eig = %.3e' % w.min())
    w = np.clip(w, 0.0, None)
    return (v * np.sqrt(w)) @ v.conj().T, w


# ----------------------------------------------------------------------
# Validation of the KMAT file itself
# ----------------------------------------------------------------------

def check_hermiticity(d, tol=1e-10):
    """Max Hermiticity violation of K, Kdot, Hconst, Oconst."""
    worst = 0.0
    for A in (d.K, d.Kdot):
        diff = A - A.conj().transpose(0, 1, 2, 4, 3)
        worst = max(worst, float(np.abs(diff).max()))
    for A in (d.Hconst, d.Oconst):
        diff = A - A.conj().transpose(0, 1, 3, 2)
        worst = max(worst, float(np.abs(diff).max()))
    return worst


def _interp_enu(enu, arrE, E):
    """Local cubic Lagrange interpolation of arrE (nE, ...) at energy E."""
    x = np.asarray(enu, dtype=float)
    n = len(x)
    if n < 4:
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


def check_bands_against_const(d, isp=0, tol_sigma=1e-4, verbose=True):
    """Consistency: at each k, the generalized eigenvalues eps of
    (Hconst, Oconst) must make K(k, eps) singular.

    K(k,E) is tabulated on the ENU mesh; it is interpolated in E (local
    cubic Lagrange) and sigma_min(K(k,E)) is minimized in the bracketing
    interval of each band energy eps.  A small minimum confirms
    det K(k,E)=0 at the NMTO bands.  Returns the worst minimum found."""
    worst = 0.0
    for ik in range(d.nkp):
        w, _ = geigh(d.Hconst[isp, ik], d.Oconst[isp, ik])
        for eps in w:
            def sig(E):
                K = _interp_enu(d.enu, d.K[isp, ik], E)
                return np.linalg.svd(K, compute_uv=False).min()
            ie = int(np.clip(np.searchsorted(d.enu, eps), 1, d.nenu - 1))
            lo, hi = d.enu[ie - 1], d.enu[ie]
            for _ in range(60):                    # golden-section minimization
                m1 = lo + 0.381966 * (hi - lo)
                m2 = hi - 0.381966 * (hi - lo)
                if sig(m1) < sig(m2):
                    hi = m2
                else:
                    lo = m1
            smin = sig(0.5 * (lo + hi))
            worst = max(worst, float(smin))
            if verbose and smin > tol_sigma:
                print('  k=%d band eps=%.5f: min sigma_min(K)=%.3e'
                      % (ik + 1, eps, smin))
    return worst
