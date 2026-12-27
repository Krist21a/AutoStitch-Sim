"""Finite 420006 jaw faces and frictional contact with a round filament (SI).

Use the same inner boxes as the free needle. Each leaf can carry a thin,
compliant friction lining. The hard box is always checked independently.
"""

import numpy as np
from numba import njit

from .running_thread import RADIUS

BUFFER = 0.000003


@njit(cache=True)
def box_distance(a, b, size):
    # Minimise squared distance to an AABB along a finite segment. The
    # derivative is monotone, including on parallel and clipped portions.
    lo, hi = 0.0, 1.0
    for i in range(19):
        s = 0.0 if i == 0 else 1.0 if i == 1 else (lo + hi) / 2
        slope = 0.0
        for k in range(3):
            v = b[k] - a[k]
            u = a[k] + s * v
            slope += v * (u - min(size[k], max(-size[k], u)))
        if (i == 0 and slope >= 0) or (i == 1 and slope <= 0):
            break
        if slope > 0:
            hi = s
        else:
            lo = s
    v = np.empty(3)
    for k in range(3):
        u = a[k] + s * (b[k] - a[k])
        v[k] = u - min(size[k], max(-size[k], u))
    return s, v, np.sqrt(v @ v)


@njit(cache=True)
def boxes(p, w, edges, count, frames, size, measure):
    gap = 1.0
    local = np.empty((count, 3))
    for j in range(4):
        f = frames[j]
        for i in range(count):
            for k in range(3):
                local[i, k] = (
                    (p[i, 0] - f[0, 0]) * f[k + 1, 0]
                    + (p[i, 1] - f[0, 1]) * f[k + 1, 1]
                    + (p[i, 2] - f[0, 2]) * f[k + 1, 2]
                )
        for i in edges:
            far = False
            for k in range(3):
                r = size[k] + RADIUS + 0.00006
                if (
                    min(local[i, k], local[i + 1, k]) > r
                    or max(local[i, k], local[i + 1, k]) < -r
                ):
                    far = True
                    break
            if far:
                continue
            s, n, d = box_distance(local[i], local[i + 1], size)
            gap = min(gap, d - RADIUS)
            if measure or d >= RADIUS + BUFFER:
                continue
            if d < 1e-12:
                # SAT for a segment crossing a box. The three face normals
                # alone overestimate the move at an oblique edge. Check
                # segment x edge normals as well, then add the wire radius.
                depth = 1.0
                direction = np.zeros(3)
                segment = local[i + 1] - local[i]
                for k in range(6):
                    normal = np.zeros(3)
                    if k < 3:
                        normal[k] = 1.0
                    else:
                        j1, j2 = (k + 1) % 3, (k + 2) % 3
                        normal[j1], normal[j2] = segment[j2], -segment[j1]
                        length = np.sqrt(normal @ normal)
                        if length < 1.0e-12:
                            continue
                        normal /= length
                    support = np.abs(normal) @ size + RADIUS + BUFFER
                    for side in (-1.0, 1.0):
                        move = support - min(
                            side * (local[i] @ normal), side * (local[i + 1] @ normal)
                        )
                        if move < depth:
                            depth = move
                            direction = side * normal
                if depth > 0.0005:
                    raise ValueError("Excessive jaw correction", j, i, depth)
                support = np.abs(direction) @ size + RADIUS + BUFFER
                for r in (i, i + 1):
                    depth = support - direction @ local[r]
                    if depth > 0 and w[r] > 0:
                        p[r] += (direction @ f[1:]) * depth
                        local[r] += direction * depth
                continue
            weight = (1 - s) ** 2 * w[i] + s * s * w[i + 1]
            if weight == 0:
                continue
            scale = (RADIUS + BUFFER - d) / (d * weight)
            scale = min(scale, 0.000055 / (d * max(w[i] * (1 - s), w[i + 1] * s)))
            for k in range(3):
                a = scale * (n[0] * f[1, k] + n[1] * f[2, k] + n[2] * f[3, k])
                p[i, k] += w[i] * (1 - s) * a
                p[i + 1, k] += w[i + 1] * s * a
                local[i + 1, k] += w[i + 1] * s * scale * n[k]
    return gap


@njit(cache=True)
def lining(
    p, old, w, count, frames, prev, size, layer, stiffness, mu, mass_h2, accum, readout
):
    # Collocated lining springs (one patch per vertex). Accumulate impulses
    # across iterations so the Coulomb budget is spent only once per step.
    readout[:] = 0.0
    for k in range(2):
        f, g = frames[2 * k], frames[2 * k + 1]
        for i in range(count):
            if (
                not w[i]
                or abs(p[i, 0] - f[0, 0]) > 0.004
                or abs(p[i, 1] - f[0, 1]) > 0.004
                or abs(p[i, 2] - f[0, 2]) > 0.004
            ):
                continue
            force = np.zeros(2)
            direction = np.zeros(3)
            convect = np.zeros(3)
            for j in range(2):
                a = frames[2 * k + j]
                b = prev[2 * k + j]
                side = 1 - 2 * j
                x = y = z = 0.0
                for m in range(3):
                    v = p[i, m] - a[0, m]
                    x += v * a[1, m]
                    y += v * a[2, m]
                    z += v * a[3, m]
                if abs(y) > size[1] or abs(z) > size[2] or side * x < size[0]:
                    continue
                depth = RADIUS + layer + size[0] - side * x
                if depth <= 0:
                    continue
                force[j] = stiffness * depth
                for m in range(3):
                    direction[m] += side * a[1, m] * force[j]
                    convect[m] += (
                        a[0, m]
                        - b[0, m]
                        + x * (a[1, m] - b[1, m])
                        + y * (a[2, m] - b[2, m])
                        + z * (a[3, m] - b[3, m])
                    ) * force[j]
            total = force[0] + force[1]
            if total <= 0:
                continue
            # Normal compliance solved implicitly and tangential trial
            # traction projected onto the dry friction cone.
            normal = f[1] + g[1]
            normal /= np.sqrt(normal @ normal)
            speed = p[i] - old[i] - convect / total
            speed -= (speed @ normal) * normal
            previous = accum[k, i]
            tan = previous - (previous @ normal) * normal - speed * mass_h2 / w[i]
            tan *= min(1.0, mu * total / max(1.0e-15, np.sqrt(tan @ tan)))
            normal_step = (direction @ normal - previous @ normal) / (
                mass_h2 / w[i] + stiffness * ((force[0] > 0) + (force[1] > 0))
            )
            correction = normal_step * normal + (
                tan - previous + (previous @ normal) * normal
            ) * (w[i] / mass_h2)
            correction *= min(
                1.0, 0.000055 / max(1.0e-12, np.sqrt(correction @ correction))
            )
            p[i] += correction
            previous += correction * mass_h2 / w[i]
            readout[k, 0] += force[0]
            readout[k, 1] += force[1]
            readout[k, 2:] -= previous


@njit(cache=True)
def pinch_corner(p, w, edges, frames, size):
    # Nearly antiparallel normals at the hinge stall one-face-at-a-time
    # projection. Solve the 2x2 normal complementarity problem on the
    # shared finite segment, not two independent point contacts.
    for k in (0, 2):
        for i in edges:
            if (
                abs(p[i, 0] - frames[k, 0, 0]) > 0.007
                or abs(p[i, 1] - frames[k, 0, 1]) > 0.007
                or abs(p[i, 2] - frames[k, 0, 2]) > 0.007
            ):
                continue
            N = np.empty((2, 3))
            s = np.empty(2)
            e = np.empty(2)
            near = True
            for j in range(2):
                f = frames[k + j]
                x = f[1:] @ (p[i] - f[0])
                y = f[1:] @ (p[i + 1] - f[0])
                t, v, d = box_distance(x, y, size)
                if d > RADIUS + 0.000035 or d < 1.0e-12:
                    near = False
                    break
                N[j] = v @ f[1:] / d
                e[j] = RADIUS + BUFFER - d
                s[j] = t
            if not near or max(e) <= 0:
                continue
            a = w[i] * (1 - s[0]) ** 2 + w[i + 1] * s[0] ** 2
            c = w[i] * (1 - s[1]) ** 2 + w[i + 1] * s[1] ** 2
            b = (N[0] @ N[1]) * (
                w[i] * (1 - s[0]) * (1 - s[1]) + w[i + 1] * s[0] * s[1]
            )
            det = a * c - b * b
            if det < 1e-12:
                continue
            l = (e[0] * c - e[1] * b) / det
            r = (e[1] * a - e[0] * b) / det
            if min(l, r) < 0:
                continue
            u = w[i] * ((1 - s[0]) * l * N[0] + (1 - s[1]) * r * N[1])
            v = w[i + 1] * (s[0] * l * N[0] + s[1] * r * N[1])
            rate = min(1.0, 0.000055 / np.sqrt(max(u @ u, v @ v, 1.0e-18)))
            p[i] += rate * u
            p[i + 1] += rate * v
