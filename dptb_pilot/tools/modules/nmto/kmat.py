"""Streaming KMAT v1.0/v1.1 validation against the supplied Fortran writer."""
from __future__ import annotations

import math
from pathlib import Path
import struct

from .common import path, positive


def inspect_kmat(file: Path, transport: bool, matrices: bool, tolerance: float) -> dict:
    import numpy as np

    positive(tolerance, 'hermiticity_tolerance')
    size = file.stat().st_size
    with file.open('rb') as stream:
        def read(n):
            b = stream.read(n)
            if len(b) != n:
                raise ValueError('Truncated KMAT file')
            return b

        magic = read(8)
        if magic not in (b'KMATv1.0', b'KMATv1.1'):
            raise ValueError(f'Unsupported KMAT magic: {magic!r}')
        newer = magic == b'KMATv1.1'
        dims = struct.unpack('<9i' if newer else '<8i', read(36 if newer else 32))
        ldim, idim, nsp, nkp, nenu, nx, ny, nz = dims[1:] if newer else dims
        lidim = dims[0] if newer else ldim + idim
        if min(ldim, nsp, nkp, nenu) <= 0 or idim < 0 or lidim != ldim + idim:
            raise ValueError(f'Invalid KMAT dimensions: {dims}')
        # Validate the exact file length before using any file-controlled dimensions.
        record_size = 8 + 32 * ((nenu + 1) * ldim**2 + (nenu * lidim**2 if newer else 0))
        expected = 8 + 4 * len(dims) + 24 + 8 * nenu + 32 * nkp + nsp * nkp * record_size
        if expected != size:
            raise ValueError(f'KMAT size mismatch: expected {expected} bytes, found {size}')
        alat, vmtz, efermi = struct.unpack('<3d', read(24))
        if alat <= 0 or not all(math.isfinite(v) for v in (alat, vmtz, efermi)):
            raise ValueError('Invalid KMAT lattice/energy metadata')
        energies = np.frombuffer(read(8 * nenu), dtype='<f8')
        if not np.isfinite(energies).all() or (nenu > 1 and not (np.diff(energies) > 0).all()):
            raise ValueError('ENU must be finite and strictly increasing')
        bk = np.frombuffer(read(24 * nkp), dtype='<f8').reshape(nkp, 3)
        weights = np.frombuffer(read(8 * nkp), dtype='<f8')
        if not np.isfinite(bk).all() or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('Invalid KMAT k points or weights')
        if transport:
            if min(nx, ny, nz) <= 0 or nx * ny * nz != nkp or nenu < 2:
                raise ValueError('Transport requires nmrs full-BZ mesh and at least two ENU points')
            points = np.round(np.mod(bk, 1), 8) % 1
            axes = [np.unique(points[:, i]) for i in range(3)]
            if [len(a) for a in axes] != [nx, ny, nz] or len(np.unique(points, axis=0)) != nkp:
                raise ValueError('KMAT does not contain a complete Cartesian k mesh')
            for a in axes:
                steps = np.diff(np.r_[a, a[0] + 1])
                if not np.allclose(steps, 1 / len(a), atol=2e-8, rtol=0):
                    raise ValueError('KMAT k mesh is not uniformly spaced')
            if not np.allclose(weights / weights.sum(), 1 / nkp, atol=1e-10):
                raise ValueError('Transport requires uniform full-BZ weights')
        worst = 0.0
        for isp in range(nsp):
            for ik in range(nkp):
                if struct.unpack('<2i', read(8)) != (isp + 1, ik + 1):
                    raise ValueError('KMAT spin/k record order mismatch')
                if not matrices:
                    stream.seek(record_size - 8, 1)
                    continue
                groups = ([(lidim, 2 * nenu)] if newer else []) + [(ldim, 2 * nenu + 2)]
                for dimension, count in groups:
                    for _ in range(count):
                        a = np.frombuffer(read(16 * dimension**2), dtype='<c16').reshape((dimension, dimension), order='F')
                        if not np.isfinite(a).all():
                            raise ValueError('KMAT contains nonfinite matrix entries')
                        error = float(np.max(np.abs(a - a.conj().T)))
                        worst = max(error, worst)
        if matrices and worst > tolerance:
            raise ValueError(f'KMAT Hermiticity error {worst} exceeds {tolerance}')
    return dict(version=magic.decode(), ldim=ldim, idim=idim, lidim=lidim, nsp=nsp,
                nkp=nkp, nenu=nenu, kmesh=[nx, ny, nz], alat_bohr=alat, vmtz_ry=vmtz,
                efermi_ry=efermi, energies_ry=energies.tolist(), size_bytes=size,
                hermiticity_error=worst if matrices else None,
                full_bz_checked=transport, matrices_checked=matrices)


def nmto_validate_kmat(kmat_file: Path, for_transport: bool = False,
                       check_matrices: bool = True, hermiticity_tolerance: float = 1e-8) -> dict:
    """Validate both KMAT formats, exact size, record order, finite values and Hermiticity.

    Parameters
    ----------
    kmat_file : Path
        KMAT emitted by the patched NMTO writer.
    for_transport : bool
        Also require a complete uniform Cartesian mesh suitable for the example FT.
    check_matrices : bool
        Stream through matrix records for finite-value and Hermiticity checks.
    hermiticity_tolerance : float
        Maximum absolute matrix Hermiticity error.
    """
    file = path(kmat_file)
    return {'status': 'succeeded', 'kmat_file': file,
            'header': inspect_kmat(file, for_transport, check_matrices, hermiticity_tolerance)}
