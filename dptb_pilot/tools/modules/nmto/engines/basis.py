"""Conventions used by the supplied SNS numerical modules (Ry and Bohr)."""
RY = 13.605693122994


def herm(matrix):
    return .5 * (matrix + matrix.conj().T)
