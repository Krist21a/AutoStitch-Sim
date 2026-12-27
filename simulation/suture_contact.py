"""Shared finite-segment checks for paid-out and fixed-supply material."""

import numpy as np
from numba import njit

from .closure import ground
from .filament import contact, nearest

RADIUS = 0.000155
SKIN = RADIUS + 0.000055


@njit(cache=True)
def seat(g, x, y):
    return (
        max(
            ground(g, x, y),
            ground(g, x + SKIN, y),
            ground(g, x - SKIN, y),
            ground(g, x, y + SKIN),
            ground(g, x, y - SKIN),
        )
        + SKIN
    )


@njit(cache=True)
def floor(p, old, w, edges, g, measure, high=0.611):
    hits = 0
    gap = 1.0
    for i in edges:
        if min(p[i, 2], p[i + 1, 2]) > high:
            continue
        dx, dy = p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]
        n = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / 0.00011)))
        for k in range(n + 1):
            t = k / n
            s = 1 - t
            x = s * p[i, 0] + t * p[i + 1, 0]
            y = s * p[i, 1] + t * p[i + 1, 1]
            z = s * p[i, 2] + t * p[i + 1, 2]
            if z > high:
                continue
            dist = z - seat(g, x, y)
            gap = min(gap, dist + SKIN - RADIUS)
            den = w[i] * s * s + w[i + 1] * t * t
            if measure or dist >= 0 or den < 0.001:
                continue
            hits += 1
            vx = x - s * old[i, 0] - t * old[i + 1, 0]
            vy = y - s * old[i, 1] - t * old[i + 1, 1]
            slip = min(1.0, -0.36 * dist / max(1e-12, np.sqrt(vx * vx + vy * vy)))
            for j, h in ((i, s), (i + 1, t)):
                a = h * w[j] / den
                p[j, 0] -= vx * a * slip
                p[j, 1] -= vy * a * slip
                p[j, 2] -= dist * a
    return hits, gap


@njit(cache=True)
def tools(p, old, w, edges, first, radii, active, measure, stats, arm_count=8):
    pair = np.empty((1, 2), np.int64)
    for k in range(len(radii)):
        j = first + 2 * k
        margin = radii[k] + SKIN
        for i in edges:
            # The swage is the common endpoint of thread and needle.
            if active > 0 and k == len(radii) - 1 and i == active - 1:
                continue
            far = False
            for a in range(3):
                if (
                    min(p[i, a], p[i + 1, a]) > max(p[j, a], p[j + 1, a]) + margin
                    or max(p[i, a], p[i + 1, a]) < min(p[j, a], p[j + 1, a]) - margin
                ):
                    far = True
                    break
            if far:
                continue
            d = nearest(p, i, j)[5]
            c = 2 if k < arm_count else 3
            if measure:
                stats[4 + c] = min(stats[4 + c], d - margin + SKIN - RADIUS)
            elif d < margin:
                pair[0, 0] = i
                pair[0, 1] = j
                stats[c] += contact(p, old, w, pair, 1, margin, 0.26)
