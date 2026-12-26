"""Offline synthetic identification experiment, isolated from motion control.

World to optical frame: c = A @ (tcp_position + tcp_rotation @ marker) + b.
The projection callback is the only source of images for interactive probing.
"""

from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Degenerate(ValueError):
    pass


def unit(x):
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length < 1e-10:
        raise Degenerate("zero baseline")
    return x / length


def rays(K, uv):
    return np.linalg.solve(K, np.column_stack((uv, np.ones(len(uv)))).T).T


def project(K, points):
    q = points @ K.T
    if np.min(q[:, 2]) <= 0:
        raise Degenerate("negative depth")
    return q[:, :2] / q[:, 2:]


def interact(K, position, axis, observe, radius=0.006):
    """Rotate a semicircle around its diameter until the image arc collapses.

    A scalar bracket search substitutes for the paper's adaptive regulator.
    The marker offset is constant within each fixed-orientation probe.
    """
    axis = unit(axis)
    v = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis))]))
    w = np.cross(axis, v)
    uv = observe(position + radius * np.outer([-1.0, 1.0], axis))
    d = uv[1] - uv[0]
    if np.linalg.norm(d) < 12:
        raise Degenerate("foreshortened diameter")
    normal = unit(np.array([-d[1], d[0]]))
    samples = np.linspace(0.2, np.pi - 0.2, 11)

    def measure(angle):
        ortho = np.cos(angle) * v + np.sin(angle) * w
        curve = np.outer(np.cos(samples), axis) + np.outer(np.sin(samples), ortho)
        offsets = (observe(position + radius * curve) - uv[0]) @ normal
        return np.mean(offsets), np.sqrt(np.mean(offsets**2)), np.cross(axis, ortho)

    lo, hi = 0.0, np.pi
    sign = measure(lo)[0]
    if sign * measure(hi)[0] > 0:
        raise Degenerate("unbracketed line")
    best = np.inf
    for _ in range(17):
        angle = 0.5 * (lo + hi)
        err, rms, n = measure(angle)
        if rms < best:
            best, plane = rms, n
        if err * sign > 0:
            lo = angle
        else:
            hi = angle
    if best > 1.0:
        raise Degenerate("unsettled projection")
    return plane, unit(np.cross(*rays(K, uv))), best


def align_normals(base, camera):
    # Plane normals are unoriented. Enumerate signs only for small batches.
    if len(base) != len(camera) or not 3 <= len(base) <= 8:
        raise Degenerate("need three to eight planes")
    if any(np.linalg.svd(m, compute_uv=False)[1] < 0.05 for m in (base, camera)):
        raise Degenerate("parallel planes")
    options = []
    for signs in product((-1, 1), repeat=len(base)):
        c = camera * np.asarray(signs)[:, None]
        u, _, v = np.linalg.svd(c.T @ base)
        R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
        options.append((np.linalg.norm(base @ R.T - c), R))
    options.sort(key=lambda z: z[0])
    if options[1][0] - options[0][0] < 1e-5:
        raise Degenerate("ambiguous signs")
    return options[0][1]


def identify(K, R, p, U, uv):
    """Eliminate depth for b, marker, then jointly refine nine parameters."""
    axes = rays(K, uv)
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    proj = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    M = np.concatenate([proj, proj @ R @ U], axis=2).reshape(-1, 6)
    y = -np.einsum("nij,nj->ni", proj, p @ R.T).ravel()
    init, _, rank, s = np.linalg.lstsq(M, y, rcond=1e-9)
    if rank < 6 or s[0] / s[-1] > 1e4:
        raise Degenerate("insufficient orientation diversity")

    def residual(x):
        xyz = p + U @ x[6:]
        return (
            project(K, Rotation.from_rotvec(x[:3]).apply(xyz) + x[3:6]) - uv
        ).ravel()

    fit = least_squares(
        residual,
        np.r_[Rotation.from_matrix(R).as_rotvec(), init],
        loss="soft_l1",
        f_scale=0.5,
        x_scale="jac",
        max_nfev=100,
    )
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 9:
        raise Degenerate("unobservable refinement")
    return (R, init[:3], init[3:]), (
        Rotation.from_rotvec(fit.x[:3]).as_matrix(),
        fit.x[3:6],
        fit.x[6:],
    )
