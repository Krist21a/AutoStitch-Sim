"""Optional finite-compression term for the existing flexcomp tetrahedra."""

import numpy as np
from numba import njit


@njit(cache=True)
def bulk_force(x, cells, determinant, bulk, force):
    """Replace the quadratic volumetric compression potential by log-squared.

    Add K V0/2 * (log(J)^2 - (J-1)^2) for J<1, where J=V/V0.
    Zero value, slope and tangent at J=1. This is an additional conservative
    term, not an inversion repair. The existing signed-volume veto remains.
    """
    energy = 0.0
    for e in range(len(cells)):
        i, j, k, l = cells[e]
        ax, ay, az = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1], x[j, 2] - x[i, 2]
        bx, by, bz = x[k, 0] - x[i, 0], x[k, 1] - x[i, 1], x[k, 2] - x[i, 2]
        cx, cy, cz = x[l, 0] - x[i, 0], x[l, 1] - x[i, 1], x[l, 2] - x[i, 2]
        g0 = by * cz - bz * cy
        g1 = bz * cx - bx * cz
        g2 = bx * cy - by * cx
        J = (ax * g0 + ay * g1 + az * g2) / determinant[e]
        if J <= 0:
            raise ValueError("Nonpositive volume at start of compression solve")
        if J >= 1:
            continue
        logJ = np.log(J)
        energy += bulk * abs(determinant[e]) * (logJ * logJ - (J - 1.0) ** 2) / 12.0
        scale = -bulk * np.sign(determinant[e]) * (logJ / J - (J - 1.0)) / 6.0
        for s, ga, gb, gc in (
            (0, g0, cy * az - cz * ay, ay * bz - az * by),
            (1, g1, cz * ax - cx * az, az * bx - ax * bz),
            (2, g2, cx * ay - cy * ax, ax * by - ay * bx),
        ):
            force[j, s] += scale * ga
            force[k, s] += scale * gb
            force[l, s] += scale * gc
            force[i, s] -= scale * (ga + gb + gc)
    return energy
