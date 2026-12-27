"""Reduced transverse modes of the scene pad and sliding suture channels, SI."""

import json
from pathlib import Path

import numpy as np
from numba import njit

from .sources import SCENE, input_sha
from .wound import STEP, XY, height, rows

# Two opposite lips per mode, zero displacement at the ends of the patch.
DY = 0.007 / 3
MID = 10
NY = 2 * MID + 1
ZCUT = 0.60945
SEAT = 0.61066
SLOT = 0.00065
WIDTH = 0.032
BRIDGES = 28


def holes_from_run(folder=None):
    from evaluation.suture_audit import nominal

    if folder is None:
        return np.vstack([nominal(o) for o in rows()])
    path = Path(folder)
    meta = json.loads((path / "setup.json").read_text(encoding="utf-8"))
    report = json.loads((path / "audit.json").read_text(encoding="utf-8"))
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    if not (
        meta["simulated"]
        and meta["scene"] == input_sha(SCENE)
        and meta["baseline"] == input_sha("calibration/scene_reference.json")
        and report["passed"]
        and result["phase"] == "Done"
        and result["cycles"] == 3
    ):
        raise ValueError("An audited three-stitch scene run is required")
    from evaluation.suture_setup import Setup

    if meta.get("dynamic_thread"):
        line = json.loads((path / "thread.json").read_text(encoding="utf-8"))
        if not line["passed"] or line["ticks"] != report["ticks"]:
            raise ValueError("Failed exterior thread audit")
    return validate_holes(result["tails"], Setup(path).entry)


def validate_holes(points, entry):
    from evaluation.suture_audit import nominal

    holes = np.asarray(points, dtype=float).copy()
    if (
        holes.shape != (12, 3)
        or not np.isfinite(holes).all()
        or np.max(abs(height(holes[:, :2]) - holes[:, 2])) > 0.00012
    ):
        raise ValueError("Channel geometry does not match the reference surface")
    expected = np.vstack([nominal(o, entry) for o in rows()])
    if np.max(np.linalg.norm(holes - expected, axis=1)) > 0.002:
        raise ValueError("Channel outside the three-stitch patch")
    return holes


def profile(holes):
    return lip_profile(holes[5, 1])


def lip_profile(y0):
    lip = np.empty((NY, 2))
    x = np.arange(-0.014, 0.014, 0.000025)
    for i in range(NY):
        y = y0 + (i - MID) * DY
        z = height(np.column_stack((x, x * 0 + y)))
        low = np.where((z[:-1] >= ZCUT) & (z[1:] < ZCUT))[0]
        high = np.where((z[:-1] < ZCUT) & (z[1:] >= ZCUT))[0]
        segments = [
            (a, b) for a in low for b in high if a < b and z[a + 1 : b + 1].max() < ZCUT
        ]
        if not segments:
            raise ValueError("Missing wound margin")
        a, b = max(segments, key=lambda t: t[1] - t[0])
        for side, j in enumerate((a, b)):
            lip[i, side] = x[j] + (x[j + 1] - x[j]) * (ZCUT - z[j]) / (z[j + 1] - z[j])
    return lip


@njit(cache=True)
def local(lip, u, y0, y):
    s = max(0.0, min(NY - 1.0, MID + (y - y0) / DY))
    i = min(NY - 2, int(s))
    a = s - i
    l = (1 - a) * lip[i, 0] + a * lip[i + 1, 0]
    r = (1 - a) * lip[i, 1] + a * lip[i + 1, 1]
    return l, r, (1 - a) * u[i] + a * u[i + 1]


@njit(cache=True)
def basis(x, l, r):
    if x < l:
        return max(0.0, (x + WIDTH) / (WIDTH + l))
    if x > r:
        return -max(0.0, (WIDTH - x) / (WIDTH - r))
    return 1.0 - 2.0 * (x - l) / (r - l)


@njit(cache=True)
def material_x(x, l, r, d):
    if x < -WIDTH or x > WIDTH:
        return x
    if x < l + d:
        return (x + WIDTH) * (WIDTH + l) / (WIDTH + l + d) - WIDTH
    if x > r - d:
        return WIDTH - (WIDTH - x) * (WIDTH - r) / (WIDTH - r + d)
    return l + (x - l - d) * (r - l) / (r - l - 2 * d)


@njit(cache=True)
def ground(grid, x, y):
    s = (x - XY[0]) / STEP
    t = (y - XY[1]) / STEP
    i, j = int(s), int(t)
    if s < 0 or t < 0 or i >= grid.shape[0] - 1 or j >= grid.shape[1] - 1:
        raise ValueError("Thread left the reference patch")
    a, b = s - i, t - j
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, j + 1]) + a * (
        (1 - b) * grid[i + 1, j] + b * grid[i + 1, j + 1]
    )


@njit(cache=True)
def obstacle(grid, lip, u, y0, x, y, buffer):
    if len(lip) == 0:
        # This grid already contains the current 3D deformation.
        return max(
            ground(grid, x, y),
            ground(grid, x - buffer, y),
            ground(grid, x + buffer, y),
            ground(grid, x, y - buffer),
            ground(grid, x, y + buffer),
        )
    l, r, d = local(lip, u, y0, y)
    z = ground(grid, material_x(x, l, r, d), y)
    # A tube cannot fall through a gap narrower than its diameter.
    if buffer:
        z = max(
            z,
            ground(grid, material_x(x - buffer, l, r, d), y),
            ground(grid, material_x(x + buffer, l, r, d), y),
        )
    return z


@njit(cache=True)
def route(h, lip, u, out, grad):
    # A frictional eyelet at each measured portal. Within the pad the
    # channel is reduced to a chord. Only two spans cross above the skin.
    grad[:] = 0.0
    weights = np.empty(12)
    y0 = h[5, 1]
    for i in range(12):
        x, y, z = h[i, 0], h[i, 1], h[i, 2]
        l, r, d = local(lip, u, y0, y)
        weights[i] = basis(x, l, r)
        out[i, 0] = x + weights[i] * d
        out[i, 1] = y
        out[i, 2] = z
    length = 0.0
    for i in range(11):
        a = i + 1
        dx = out[i, 0] - out[a, 0]
        dy = out[i, 1] - out[a, 1]
        dz = out[i, 2] - out[a, 2] if i % 4 != 3 else 0.0
        size = np.sqrt(dx * dx + dy * dy + dz * dz)
        length += size
        for j in (i, a):
            s = MID + (h[j, 1] - y0) / DY
            k = int(s)
            f = weights[j] * (dx if j == i else -dx) / size
            grad[k] += (1 - s + k) * f
            grad[k + 1] += (s - k) * f
    for i in (0, 3, 4, 7, 8, 11):
        length += SEAT - out[i, 2]
    return length


@njit(cache=True)
def step_lips(lip, u, v, dt, grad, tension, external):
    # Inward generalized forces are obtained from virtual work -T dL/du.
    # The stop models finite thickness of the two apposed channel walls.
    mass = 0.000065
    for i in range(1, NY - 1):
        load = external[i] - tension * grad[i]
        accel = (
            load - 0.055 * u[i] + 1.35 * (u[i - 1] - 2 * u[i] + u[i + 1]) - 0.007 * v[i]
        ) / mass
        v[i] += dt * accel
    for i in range(1, NY - 1):
        limit = max(0.0, (lip[i, 1] - lip[i, 0] - SLOT) * 0.5)
        u[i] += v[i] * dt
        if u[i] > limit:
            u[i] = limit
            v[i] = min(0.0, v[i])
        if u[i] < 0:
            u[i] = 0.0
            v[i] = max(0.0, v[i])


@njit(cache=True)
def press(p, old, w, edges, grid, lip, u, y0, skin, mu):
    n = 0
    cutoff = 0.61095 if len(lip) else np.inf
    for i in edges:
        if min(p[i, 2], p[i + 1, 2]) > cutoff:
            continue
        if w[i] + w[i + 1] == 0:
            continue
        m = max(
            1,
            int(
                np.ceil(
                    np.sqrt((p[i, 0] - p[i + 1, 0]) ** 2 + (p[i, 1] - p[i + 1, 1]) ** 2)
                    / 0.00013
                )
            ),
        )
        for j in range(m + 1):
            a = j / m
            b = 1 - a
            z = p[i, 2] * b + p[i + 1, 2] * a
            if z > cutoff:
                continue
            den = w[i] * b * b + w[i + 1] * a * a
            if den < 0.02:
                continue
            x = p[i, 0] * b + p[i + 1, 0] * a
            y = p[i, 1] * b + p[i + 1, 1] * a
            diff = obstacle(grid, lip, u, y0, x, y, skin) + skin - z
            if diff <= 0:
                continue
            dx = x - b * old[i, 0] - a * old[i + 1, 0]
            dy = y - b * old[i, 1] - a * old[i + 1, 1]
            slip = min(1.0, diff * mu / max(1.0e-14, np.sqrt(dx * dx + dy * dy)))
            for k, weight in ((i, b), (i + 1, a)):
                t = weight * w[k] / den
                p[k, 2] += diff * t
                p[k, 0] -= dx * slip * t
                p[k, 1] -= dy * slip * t
            n += 1
    return n
