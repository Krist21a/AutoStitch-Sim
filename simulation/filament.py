"""Discrete extensible strings in SI. Segment contacts, no prescribed knot geometry."""

import numpy as np
from numba import njit

from .closure import press


@njit(cache=True)
def nearest(p, i, j):
    # Closest points on finite segments, including parallel and end contacts.
    x = p[i + 1, 0] - p[i, 0]
    y = p[i + 1, 1] - p[i, 1]
    z = p[i + 1, 2] - p[i, 2]
    a = p[j + 1, 0] - p[j, 0]
    b = p[j + 1, 1] - p[j, 1]
    c = p[j + 1, 2] - p[j, 2]
    u = p[i, 0] - p[j, 0]
    v = p[i, 1] - p[j, 1]
    w = p[i, 2] - p[j, 2]
    xx = x * x + y * y + z * z
    aa = a * a + b * b + c * c
    xa = x * a + y * b + z * c
    xu = x * u + y * v + z * w
    au = a * u + b * v + c * w
    det = xx * aa - xa * xa
    s = min(1.0, max(0.0, (xa * au - aa * xu) / det)) if det > 1e-30 else 0.0
    t = (xa * s + au) / max(1.0e-20, aa)
    if t < 0.0 or t > 1.0:
        t = max(0.0, min(1.0, t))
        s = min(1.0, max(0.0, (t * xa - xu) / max(1.0e-20, xx)))
    u += s * x - t * a
    v += s * y - t * b
    w += s * z - t * c
    return s, t, u, v, w, np.sqrt(u * u + v * v + w * w)


@njit(cache=True)
def candidates(p, idx, range_, pairs):
    n = 0
    for k in range(len(idx)):
        i = idx[k]
        x0 = min(p[i, 0], p[i + 1, 0]) - range_
        x1 = max(p[i, 0], p[i + 1, 0]) + range_
        y0 = min(p[i, 1], p[i + 1, 1]) - range_
        y1 = max(p[i, 1], p[i + 1, 1]) + range_
        z0 = min(p[i, 2], p[i + 1, 2]) - range_
        z1 = max(p[i, 2], p[i + 1, 2]) + range_
        for m in range(k + 1, len(idx)):
            j = idx[m]
            if i + 1 == j:
                continue
            if (p[j, 0] < x0 and p[j + 1, 0] < x0) or (
                p[j, 0] > x1 and p[j + 1, 0] > x1
            ):
                continue
            if (p[j, 1] < y0 and p[j + 1, 1] < y0) or (
                p[j, 1] > y1 and p[j + 1, 1] > y1
            ):
                continue
            if (p[j, 2] < z0 and p[j + 1, 2] < z0) or (
                p[j, 2] > z1 and p[j + 1, 2] > z1
            ):
                continue
            if nearest(p, i, j)[5] < range_:
                if n >= len(pairs):
                    raise RuntimeError("Contact buffer overflow")
                pairs[n, 0] = i
                pairs[n, 1] = j
                n += 1
    return n


@njit(cache=True)
def contact(p, old, w, pairs, n, diameter, mu):
    count = 0
    for k in range(n):
        i, j = pairs[k, 0], pairs[k, 1]
        s, t, x, y, z, d = nearest(p, i, j)
        if d >= diameter:
            continue
        den = (
            w[i] * (1 - s) ** 2
            + w[i + 1] * s * s
            + w[j] * (1 - t) ** 2
            + w[j + 1] * t * t
        )
        if den < 1e-12:
            continue
        count += 1
        normal_length = d
        if d < 1.0e-12:
            # Recover the approach side when centre lines meet exactly.
            _, _, x, y, z, normal_length = nearest(old, i, j)
            if normal_length < 1.0e-12:
                raise ValueError("Unresolved coincident segment contact")
        x /= normal_length
        y /= normal_length
        z /= normal_length
        u = (
            (1 - s) * (p[i, 0] - old[i, 0])
            + s * (p[i + 1, 0] - old[i + 1, 0])
            - (1 - t) * (p[j, 0] - old[j, 0])
            - t * (p[j + 1, 0] - old[j + 1, 0])
        )
        v = (
            (1 - s) * (p[i, 1] - old[i, 1])
            + s * (p[i + 1, 1] - old[i + 1, 1])
            - (1 - t) * (p[j, 1] - old[j, 1])
            - t * (p[j + 1, 1] - old[j + 1, 1])
        )
        a = (
            (1 - s) * (p[i, 2] - old[i, 2])
            + s * (p[i + 1, 2] - old[i + 1, 2])
            - (1 - t) * (p[j, 2] - old[j, 2])
            - t * (p[j + 1, 2] - old[j + 1, 2])
        )
        dot = u * x + v * y + a * z
        u -= dot * x
        v -= dot * y
        a -= dot * z
        corr = diameter - d
        slip = min(1.0, mu * corr / max(1.0e-15, np.sqrt(u * u + v * v + a * a)))
        for axis, delta in enumerate(
            (x * corr - u * slip, y * corr - v * slip, z * corr - a * slip)
        ):
            q = delta / den
            p[i, axis] += w[i] * (1 - s) * q
            p[i + 1, axis] += w[i + 1] * s * q
            p[j, axis] -= w[j] * (1 - t) * q
            p[j + 1, axis] -= w[j + 1] * t * q
    return count


@njit(cache=True)
def stretch(p, w, edges, rest, lag, coef, unit, diag, rhs, sub):
    # Solve the tridiagonal J M^-1 J^T + alpha system for all edges
    # of each string. Pinned ends have zero inverse mass.
    for i in edges:
        x = p[i + 1, 0] - p[i, 0]
        y = p[i + 1, 1] - p[i, 1]
        z = p[i + 1, 2] - p[i, 2]
        d = max(1.0e-14, np.sqrt(x * x + y * y + z * z))
        x /= d
        y /= d
        z /= d
        unit[i, 0] = x
        unit[i, 1] = y
        unit[i, 2] = z
        alpha = rest[i] * coef
        rhs[i] = rest[i] - d - alpha * lag[i]
        diag[i] = w[i] + w[i + 1] + alpha
        if w[i] and i > 0 and rest[i - 1] > 0:
            off = -w[i] * (unit[i - 1, 0] * x + unit[i - 1, 1] * y + unit[i - 1, 2] * z)
            r = off / diag[i - 1]
            sub[i - 1] = off
            rhs[i] -= r * rhs[i - 1]
            diag[i] -= r * off
    for k in range(len(edges) - 1, -1, -1):
        i = edges[k]
        b = rhs[i]
        if w[i + 1] and rest[i + 1] > 0:
            b -= sub[i] * rhs[i + 1]
        b /= diag[i]
        rhs[i] = b
        lag[i] += b
        for a in range(3):
            q = b * unit[i, a]
            p[i, a] -= w[i] * q
            p[i + 1, a] += w[i + 1] * q


@njit(cache=True)
def integrate(p, old, w, edges, rest, points, dt, loss, bend, move):
    for i in points:
        if w[i] == 0:
            old[i, :] = p[i, :]
            continue
        for j in range(3):
            u = (p[i, j] - old[i, j]) * loss
            if j == 2:
                u -= 9.81 * dt * dt
            move[i, j] = u
    # Gradient of discrete curvature energy, including free-end torques.
    for i in edges:
        if i == 0 or rest[i - 1] == 0:
            continue
        a, b = rest[i - 1], rest[i]
        for j in range(3):
            e = (p[i + 1, j] - p[i, j]) * a - (p[i, j] - p[i - 1, j]) * b
            v = bend * e / (a * b)
            move[i - 1, j] -= b * v
            move[i, j] += (a + b) * v
            move[i + 1, j] -= a * v
    for i in points:
        if w[i]:
            s = min(
                1.0,
                0.000055
                / max(
                    1.0e-12,
                    np.sqrt(move[i, 0] ** 2 + move[i, 1] ** 2 + move[i, 2] ** 2),
                ),
            )
            for j in range(3):
                old[i, j] = p[i, j]
                p[i, j] += s * move[i, j]


@njit(cache=True)
def solve(
    p,
    old,
    w,
    edges,
    points,
    rest,
    dt,
    mass,
    ea,
    bend,
    mu,
    dia,
    its,
    all_edges,
    grid,
    lip,
    u,
    y0,
):
    lag = np.zeros(len(w))
    sub = np.zeros_like(w)
    diag = np.zeros_like(w)
    rhs = np.zeros_like(w)
    tmp = np.zeros_like(p)
    pairs = np.empty((len(w) * 16, 2), np.int64)
    integrate(p, old, w, edges, rest, points, dt, np.exp(-32 * dt), bend, tmp)
    n = candidates(p, all_edges, dia + 0.00025, pairs)
    floor_count = 0
    for it in range(its):
        stretch(p, w, edges, rest, lag, mass / (dt * dt * ea), tmp, diag, rhs, sub)
        contact(p, old, w, pairs, n, dia, mu)
        if it % 4 == 3 or it == its - 1:
            floor_count += press(p, old, w, edges, grid, lip, u, y0, 0.000235, 0.36)
    # Resolving the final pair may push an earlier pair back together.
    # Rebuild the contact set after stretching. If more than 20 microns
    # of the solver's buffer have been consumed, iterate normal constraints
    # at fixed material length, without applying friction a second time.
    for sweep in range(13):
        n = candidates(p, all_edges, dia + 0.00025, pairs)
        mind = dia + 0.00025
        inter = 0
        for k in range(n):
            i, j = pairs[k, 0], pairs[k, 1]
            d = nearest(p, i, j)[5]
            mind = min(mind, d)
            if d <= dia + 0.000001 and i < 128 and 128 <= j < 256:
                inter += 1
        if mind >= dia - 0.000020 or sweep == 12:
            break
        contact(p, old, w, pairs, n, dia, 0.0)
        floor_count += press(p, old, w, edges, grid, lip, u, y0, 0.000235, 0.0)
    strain = 0.0
    for i in edges:
        x = p[i + 1, 0] - p[i, 0]
        y = p[i + 1, 1] - p[i, 1]
        z = p[i + 1, 2] - p[i, 2]
        strain = max(strain, abs(np.sqrt(x * x + y * y + z * z) / rest[i] - 1))
    return -lag * (mass / dt**2), inter, floor_count, mind, strain
