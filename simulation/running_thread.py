"""Sliding exterior spans, measured needle channels and moving boundaries, SI."""

import numpy as np
from numba import njit

from .closure import ground
from .filament import candidates, contact, integrate, nearest, stretch
from .wound import surface

RADIUS = 0.000155
SKIN = RADIUS + 0.000055
PITCH = 0.00085
# Assumptions shared by the live simulation and headless recording.
EA = 0.055
MASS = 1100 * np.pi * RADIUS**2 * PITCH
MAX_PULL = 0.0002
REEL_LENGTH = 0.25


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
def floor(p, old, w, edges, g, measure):
    hits = 0
    gap = 1.0
    for i in edges:
        if min(p[i, 2], p[i + 1, 2]) > 0.611:
            continue
        dx, dy = p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1]
        n = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / 0.00011)))
        for k in range(n + 1):
            t = k / n
            s = 1 - t
            x = s * p[i, 0] + t * p[i + 1, 0]
            y = s * p[i, 1] + t * p[i + 1, 1]
            z = s * p[i, 2] + t * p[i + 1, 2]
            if z > 0.611:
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
def tools(p, old, w, edges, first, radii, active, measure, stats):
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
            c = 2 if k < 8 else 3
            if measure:
                stats[4 + c] = min(stats[4 + c], d - margin + SKIN - RADIUS)
            elif d < margin:
                pair[0, 0] = i
                pair[0, 1] = j
                stats[c] += contact(p, old, w, pair, 1, margin, 0.26)


@njit(cache=True)
def advance(p, old, w, edges, rest, targets, first, radii, g, dt, active, connected):
    # Pinned endpoints and capsules move incrementally over the control tick.
    steps = max(1, int(np.ceil(dt / 0.002)))
    h = dt / steps
    points = np.arange(first)
    tmp = np.zeros_like(p)
    diag = np.zeros_like(w)
    rhs = np.zeros_like(w)
    sub = np.zeros_like(w)
    lag = np.zeros_like(w)
    pairs = np.empty((len(p) * 16, 2), np.int64)
    stats = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    for substep in range(steps):
        integrate(p, old, w, edges, rest, points, h, np.exp(-85 * h), 0.026, tmp)
        for i in range(len(p)):
            if w[i]:
                continue
            for a in range(3):
                old[i, a] = p[i, a]
                p[i, a] += (targets[i, a] - p[i, a]) / (steps - substep)
        lag[:] = 0.0
        if active > 0 and w[active - 1] == 0:
            # Before there is room for the first mobile particle, material
            # slides freely between the guide and swage at each substep.
            delta = p[active] - p[active - 1]
            rest[active - 1] = max(1.0e-12, np.sqrt(delta @ delta))
        n = candidates(p, edges, 2 * SKIN + 0.00023, pairs)
        for it in range(18):
            stretch(p, w, edges, rest, lag, MASS / (h * h * EA), tmp, diag, rhs, sub)
            tools(p, old, w, edges, first, radii, connected, False, stats)
            stats[1] += contact(p, old, w, pairs, n, 2 * SKIN, 0.40)
            if it % 2 == 1:
                stats[0] += floor(p, old, w, edges, g, False)[0]
                if it >= 5:
                    converged = True
                    for i in edges:
                        x, y, z = (
                            p[i + 1, 0] - p[i, 0],
                            p[i + 1, 1] - p[i, 1],
                            p[i + 1, 2] - p[i, 2],
                        )
                        if (
                            abs(np.sqrt(x * x + y * y + z * z) - rest[i])
                            > 0.03 * rest[i]
                        ):
                            converged = False
                            break
                    if converged:
                        break
        if active > 0:
            stats[9] += max(0.0, -lag[active - 1] * MASS / h**2) / steps
        for attempt in range(8):
            gap = floor(p, old, w, edges, g, True)[1]
            if gap >= 0.000020 or attempt == 7:
                break
            stats[0] += floor(p, old, w, edges, g, False)[0]
        stats[4] = min(stats[4], gap)
        n = candidates(p, edges, 2 * SKIN, pairs)
        for k in range(n):
            stats[5] = min(
                stats[5], nearest(p, pairs[k, 0], pairs[k, 1])[5] - 2 * RADIUS
            )
        tools(p, old, w, edges, first, radii, connected, True, stats)
        for i in edges:
            x, y, z = (
                p[i + 1, 0] - p[i, 0],
                p[i + 1, 1] - p[i, 1],
                p[i + 1, 2] - p[i, 2],
            )
            stats[8] = max(stats[8], abs(np.sqrt(x * x + y * y + z * z) / rest[i] - 1))
    return stats


def resample(p, n):
    u = np.linspace(0, len(p) - 1, n)
    j = np.minimum(u.astype(int), len(p) - 2)
    return p[j] + (u - j)[:, None] * (p[j + 1] - p[j])


class RunningThread:
    """One sliding guide at each observed outer puncture. No phase input."""

    def __init__(self, b):
        self.g = surface()[0]
        self.ids = [
            np.array(
                [
                    b.m.geom(side + s).id
                    for side in "LR"
                    for s in ("p8", "p9", "p10jaw1", "p10jaw2")
                ]
            ),
            np.array([b.needle.m.geom(f"wire{i}").id for i in range(24)]),
        ]
        self.radii = np.concatenate(
            [obj.m.geom_size[ids, 0] for obj, ids in zip((b, b.needle), self.ids)]
        )
        self.spans = []
        self.open_span = None
        self.caps = None
        self.step(b, 0.01)

    def guide(self, a):
        p = a.copy()
        p[2] = max(p[2], seat(self.g, p[0], p[1]))
        return p

    def step(self, b, dt):
        pad = b.pad
        caps = []
        for obj, ids in zip((b, b.needle), self.ids):
            center = obj.d.geom_xpos[ids]
            v = obj.d.geom_xmat[ids, 2::3] * obj.m.geom_size[ids, 1:2]
            caps.append(np.stack((center - v, center + v), axis=1).reshape(-1, 3))
        caps = np.vstack(caps)
        pts = []
        prev = []
        weight = []
        target = []
        rest = []
        slices = []
        active = -1
        j = 0
        # Each mobile span pays out at a low-tension reel. Deposited spans
        # retain their material length and both fixed material guides.
        for k in range(len(pad.tail) // 4 + 1):
            free = k * 4 == len(pad.tail)
            a = self.guide(b.anchor if not k else pad.tail[4 * k - 1])
            z = self.guide(pad.last[1] if free else pad.tail[4 * k])
            dist = np.linalg.norm(z - a)
            existing = k < len(self.spans)
            if existing:
                p, old, length = self.spans[k]
            else:
                length = max(0.0001, dist * 1.012)
                p = np.linspace(a, z, max(2, 1 + round(length / PITCH)))
                old = p.copy()
            if free or (existing and self.open_span == k):
                # Slack take-up, with extra payout when the line wraps an obstacle.
                arc = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                length = max(0.000001, dist * 1.006, arc - 0.000055)
            n = len(p) - 1
            if length / n > 1.24 * PITCH or (n > 1 and length / n < 0.72 * PITCH):
                n = max(1, round(length / PITCH))
                p = resample(p, n + 1)
                old = resample(old, n + 1)
            slices.append((slice(j, j + n + 1), length))
            if free:
                active = j + n
            pts.append(p)
            prev.append(old)
            weight.extend([0.0] + [1.0] * (n - 1) + [0.0])
            rest.extend([length / n] * n + [0.0])
            target.append(np.vstack((a, p[1:-1], z)))
            j += n + 1
        p = np.vstack(pts + [self.caps if self.caps is not None else caps])
        old = np.vstack(prev + [p[j:]])
        self.caps = caps
        w = np.r_[weight, np.zeros(len(caps))]
        edges = np.flatnonzero(rest)
        # At the instant the swage enters the sleeve the terminal
        # exterior element still shares the swage's end cap. End adjacency
        # as soon as the tail travels one combined contact radius in tissue.
        connected = active
        if (
            len(pad.tail) % 4 == 1
            and np.linalg.norm(pad.last[1] - pad.tail[-1]) <= self.radii[-1] + SKIN
        ):
            connected = j - 1
        self.stats = advance(
            p,
            old,
            w,
            edges,
            np.asarray(rest),
            np.vstack(target + [caps]),
            j,
            self.radii,
            self.g,
            dt,
            active,
            connected,
        )
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite filament")
        self.open_span = len(slices) - 1 if active > 0 else None
        self.spans = [(p[s], old[s], length) for s, length in slices]
        # Replace the old straight spring on the exposed swage by the
        # measured terminal multiplier, limited by the feed clutch.
        if active > 0:
            old_force = 0.0
            if pad.tail:
                v = pad.tail[-1] - pad.last[1]
                old_force = pad.tension * v / max(1e-8, np.linalg.norm(v))
            v = p[active - 1] - p[active]
            pad.tension = min(MAX_PULL, self.stats[9])
            delta = pad.tension * v / max(1e-8, np.linalg.norm(v)) - old_force
            pad.load[:3] += delta
            pad.load[3:] += np.cross(pad.last[1] - b.needle.pose[:3], delta)
        # Count guide sleeves and measured needle tracts in the same
        # finite line budget as the rest lengths of all exterior spans.
        pieces = [b.anchor[None, :]]
        for k, (span, _, _) in enumerate(self.spans):
            pieces.append(span)
            if k < len(pad.paths):
                pieces.append(np.array(pad.paths[k]))
        pieces.append(pad.last[1:])
        line = np.vstack(pieces)
        self.line = line[
            np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-9]
        ]
        arc = np.linalg.norm(np.diff(self.line, axis=0), axis=1).sum()
        elastic = sum(
            np.linalg.norm(np.diff(q, axis=0), axis=1).sum() - length
            for q, _, length in self.spans
        )
        self.available = REEL_LENGTH - (arc - elastic)
        if self.available < 0 or self.available > REEL_LENGTH:
            pad.fault = "Filament feed out of range"
        if min(self.stats[4:8]) < 0:
            pad.fault = "Unresolved filament contact"

    def metrics(self):
        return dict(
            reserve_mm=1000 * self.available,
            spans=[len(x) for x, _, _ in self.spans],
            projections=self.stats[:4].astype(int).tolist(),
            gap_mm=(1000 * np.minimum(0.00005, self.stats[4:8])).tolist(),
            strain=float(self.stats[8]),
        )
