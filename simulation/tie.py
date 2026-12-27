"""Post-puncture cinch and two throws with force-controlled thread feeders."""

import numpy as np
from numba import njit

from .closure import (
    BRIDGES,
    MID,
    NY,
    SEAT,
    profile,
    route,
    step_lips,
)
from .filament import solve
from .closure import ground
from .running_thread import REEL_LENGTH
from .wound import surface

N = 128
DS = 0.0005
DT = 0.00015
MASS = 5.0e-8
EA = 1.5
RADIUS = 0.000155
PULL = 3.6
DROP = 11.7
END = PULL + DROP + 2.4


@njit(cache=True)
def hands(t, b, turn):
    # Local coordinates, x along the line joining the two standing ends.
    start = np.array([b, 0.0, 0.0])
    e = np.array([-0.015, 0.0, 0.019])
    d = start - e
    d /= np.sqrt(d @ d)
    up = np.array([-d[2], 0.0, d[0]])
    across = np.array([0.0, 1.0, 0.0])
    u = max(0.0, min(1.0, (t - 0.5) / 3))
    a = 3 * np.pi * u
    rad = 0.005
    offset = -0.004 * np.exp(-(((u - 0.66) / 0.14) ** 2))
    q = (
        0.5 * (e + start)
        + d * (0.009 * (u - 0.5) + offset)
        + rad * (-up * np.cos(a) + across * np.sin(a))
    )
    s = max(0.0, min(1.0, (t - 3.5)))
    q += s * (np.array([0.015, 0.0, 0.019]) - q)
    s = max(0.0, min(1.0, (t - 4.5) / 1.4))
    q += np.array([0.004, 0.0, -0.016]) * s
    e += np.array([-0.004, 0.0, -0.016]) * s
    if t > 6:
        shift = 0.0065
        throw = turn
        axis = np.array([0.01 - shift, 0.0, 0.019])
        axis /= np.sqrt(axis @ axis)
        side = np.array([axis[2], 0.0, -axis[0]])
        v = min(1.0, (t - 6) / 1.5)
        u = max(0.0, min(1.0, (t - 7.5) / 2))
        z = max(0.0, min(1.0, (t - 9.5) / 1.7))
        a = throw * np.pi * u
        orbit = (
            np.array([shift + 0.58 * (0.010 - shift), 0.0, 0.012])
            + axis * (0.004 * (u - 0.5))
            + 0.005 * (np.cos(a) * side + np.sin(a) * across)
        )
        e += v * (np.array([0.010, 0.0, 0.020]) - e) + z * np.array(
            [0.007, 0.0, -0.016]
        )
        q += v * (orbit - q) + z * (np.array([-0.017, 0.0, 0.004]) - orbit)
    if t < -0.15:
        fade = min(1.0, (-t - 0.15) / 1.05)
        q += fade * (np.array([-b, 0.0, 0.009]) - q)
        e += fade * (np.array([b, 0.0, 0.018]) - e)
    return q, e


@njit(cache=True)
def boundary(port, t, turn, collars=None):
    root = np.empty((2, 3))
    root[0] = port[11]
    root[1] = port[0]
    if collars is None:
        root[:, 2] = SEAT
    else:
        root[0, 2] = collars[11, 2]
        root[1, 2] = collars[0, 2]
    center = (root[0] + root[1]) * 0.5
    d = root[1] - center
    d[2] = 0.0
    b = np.sqrt(d @ d)
    d /= b
    a, bp = hands(t, b, turn)
    ends = np.empty((2, 3))
    for i in range(2):
        v = a if i == 0 else bp
        ends[i, 0] = center[0] + v[0] * d[0] - v[1] * d[1]
        ends[i, 1] = center[1] + v[0] * d[1] + v[1] * d[0]
        ends[i, 2] = center[2] + v[2]
    return root, ends


@njit(cache=True)
def bridges(port, p, old, collars=None):
    parts = len(p) // 2 - N - 1
    for a in range(2):
        j = 3 + 4 * a
        for i in range(parts + 1):
            k = N * 2 + a * (parts + 1) + i
            v = i / parts
            old[k] = p[k]
            p[k] = (1 - v) * port[j] + v * port[j + 1]
            if collars is None:
                p[k, 2] = SEAT
            else:
                p[k, 2] = (1 - v) * collars[j, 2] + v * collars[j + 1, 2]


@njit(cache=True)
def indices(n, rest, w, released):
    parts = len(w) // 2 - N - 1
    count = n[0] + n[1]
    edges = np.empty(count, dtype=np.int64)
    points = np.empty(count + 2, dtype=np.int64)
    w[:] = 0
    rest[:] = 0
    for k in range(2):
        a = k * N
        first = k * n[0]
        for j in range(n[k]):
            edges[first + j] = a + j
            points[first + k + j] = a + j
            rest[a + j] = DS
            if j:
                w[a + j] = 1.0
        points[first + k + n[k]] = a + n[k]
        if released:
            w[a + n[k]] = 1.0
    all_edges = np.empty(count + 2 * parts, dtype=np.int64)
    all_edges[:count] = edges
    for a in range(2):
        for i in range(parts):
            all_edges[count + a * parts + i] = 2 * N + a * (parts + 1) + i
    return edges, points, all_edges


@njit(cache=True)
def refill(p, old, n, k, amount, root):
    # Split or merge only next to the active material boundary.
    # No rest length change at the knot.
    a = N * k
    b = a + n[k]
    if amount > DS * 1.6:
        if n[k] >= N - 2:
            raise ValueError("Thread supply exhausted")
        if root:
            for j in range(b, a, -1):
                p[j + 1] = p[j]
                old[j + 1] = old[j]
            p[a + 1] = 0.4 * p[a + 2] + 0.6 * p[a]
            old[a + 1] = p[a + 1]
        else:
            p[b + 1] = p[b]
            old[b + 1] = old[b]
            p[b] = 0.6 * p[b] + 0.4 * p[b - 1]
            old[b] = p[b]
        n[k] += 1
        return amount - DS
    if amount < DS * 0.6:
        if n[k] < 6:
            raise ValueError("Thread fully withdrawn")
        if root:
            for j in range(a + 1, b):
                p[j] = p[j + 1]
                old[j] = old[j + 1]
        else:
            p[b - 1] = p[b]
            old[b - 1] = old[b]
        n[k] -= 1
        return amount + DS
    return amount


@njit(cache=True)
def support_bridges(p, grid):
    """Taut-string obstacle solve on each moving bridge in its vertical plane.

    The minimum-length path over nodal obstacles is their upper concave
    envelope. Bounds include the interior of every edge, not just its ends.
    """
    n = len(p) // 2 - N - 1
    hull = np.empty(n + 1, np.int64)
    lower = np.zeros(n + 1)
    contacts = 0
    for side in range(2):
        base = 2 * N + side * (n + 1)
        lower[:] = 0
        for k in range(n):
            i = base + k
            dx = p[i + 1, 0] - p[i, 0]
            dy = p[i + 1, 1] - p[i, 1]
            m = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / 0.00005)))
            for j in range(m + 1):
                t = j / m
                x = p[i, 0] + t * dx
                y = p[i, 1] + t * dy
                z = (1 - t) * p[i, 2] + t * p[i + 1, 2]
                # Keep a solver shell outside the physical thread radius.
                minimum = ground(grid, x, y) + RADIUS + 0.000025
                if minimum <= z:
                    continue
                contacts += 1
                if k == 0:
                    if t > 0:
                        lower[1] = max(lower[1], (minimum - z) / t)
                elif k == n - 1:
                    if t < 1:
                        lower[n - 1] = max(lower[n - 1], (minimum - z) / (1 - t))
                else:
                    lower[k] = max(lower[k], minimum - z)
                    lower[k + 1] = max(lower[k + 1], minimum - z)
        if lower.max() == 0:
            continue
        size = 0
        for k in range(n + 1):
            while size >= 2:
                a, b = hull[size - 2], hull[size - 1]
                if (lower[b] - lower[a]) * (k - b) > (lower[k] - lower[b]) * (b - a):
                    break
                size -= 1
            hull[size] = k
            size += 1
        for j in range(1, size):
            a, b = hull[j - 1], hull[j]
            for k in range(a + 1, b + 1):
                p[base + k, 2] += lower[a] + (lower[b] - lower[a]) * (k - a) / (b - a)
    return contacts


@njit(cache=True)
def skin_gap(p, edges, grid):
    """Include the bridges and pinned endpoints in the post-solve check."""
    gap = 1.0
    for i in edges:
        dx = p[i + 1, 0] - p[i, 0]
        dy = p[i + 1, 1] - p[i, 1]
        n = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / 0.0001)))
        for j in range(n + 1):
            f = j / n
            x = p[i, 0] + f * dx
            y = p[i, 1] + f * dy
            z = p[i, 2] + f * (p[i + 1, 2] - p[i, 2])
            gap = min(gap, z - ground(grid, x, y) - RADIUS)
    return gap


@njit(cache=True)
def evolve(
    h,
    lip,
    grid,
    p,
    old,
    n,
    w,
    rest,
    u,
    v,
    port,
    stat,
    limits,
    forces,
    local_len,
    begin,
    steps,
    turn,
    mu,
    pull,
    drag,
    iters,
    stress,
    cinch,
    collars,
    exchange,
    previous,
    block,
):
    grad = np.zeros(NY)
    external = grad.copy()
    released = begin * DT > PULL + DROP
    edges, points, all_edges = indices(n, rest, w, released)
    smallest = 1.0
    strain = 0.0
    collisions = 0
    for tick in range(begin + 1, begin + steps + 1):
        t = tick * DT - PULL
        if not len(collars):
            length = route(h, lip, u, port, grad)
        else:
            length = stat[7]
        T = max(0.0, 0.26 * (length / stat[0] - 1.0))
        if T > 0.03:
            raise ValueError("Excessive tension in channel")
        if not len(exchange):
            external[:] = 0.0
            for k in range(2):
                j = k * N
                d = p[j + 1] - p[j]
                external[MID + 3 - 6 * k] += (
                    max(0.0, forces[j])
                    * d[0]
                    * np.sign(h[0, 0] - h[11, 0])
                    * (1.0 - 2 * k)
                    / max(1.0e-12, np.sqrt(d @ d))
                )
            if t > DROP + 1.2 and stress:
                gain = max(
                    0.0, min(1.0, (t - DROP - 1.2) / 0.4, (DROP + 3.2 - t) / 0.4)
                )
                for row in (MID - 3, MID, MID + 3):
                    external[row] -= gain * stress
            step_lips(lip, u, v, DT, grad, T, external)
        else:
            # Accumulate the actual channel tension and standing strand loads
            # over the filament substeps, with no prescribed lip displacement.
            exchange[0, 0] += T
            if t > DROP + 1.2 and stress:
                exchange[0, 1] += stress * max(
                    0.0, min(1.0, (t - DROP - 1.2) / 0.4, (DROP + 3.2 - t) / 0.4)
                )
            for k in range(2):
                a = k * N
                direction = p[a + 1] - p[a]
                exchange[k + 1] += (
                    max(0.0, forces[a])
                    * direction
                    / max(1e-12, np.sqrt(direction @ direction))
                )
        if len(previous):
            # Interpolate the moving material boundary over the subcycle.
            # Instantaneous jumps at an eyelet would inject filament energy.
            previous += (collars - previous) / (block - (tick - 1) % block)
            root, grip = boundary(previous, t, turn, previous)
            bridges(previous, p, old, previous)
            collisions += support_bridges(p, grid)
        else:
            root, grip = boundary(port, t, turn)
            bridges(port, p, old)
        changed = False
        if t > DROP and not released:
            released = True
            changed = True
        for k in range(2):
            a = k * N
            p[a] = root[k]
            end = a + n[k]
            diff = max(0.0, forces[a]) - T
            slip = np.sign(diff) * min(0.014, 10.0 * max(0.0, abs(diff) - drag)) * DT
            if tick < 100:
                slip = 0.0
            # The core and the standing ends exchange exactly the same
            # amount of unstretched material through the eyelets.
            stat[0] -= slip
            local_len[k, 0] += slip
            stat[5 + k] += slip
            if not released:
                ref = (
                    ((0.00012 if t < 4.5 else 0.00034) if k == 0 else 0.002)
                    if t < 4.5 or 6.0 < t < 9.5
                    else 0.001
                )
                # Ramp the target for the final opposing pull. Both
                # feeders remain free to pay out and fully release at DROP.
                if t >= 9.5:
                    ref += (cinch - 0.001) * min(1.0, (t - 9.5) / 0.8)
                if t < 0:
                    ref = pull * min(1.0, (t + PULL) / 0.45)
                r = grip[k] - p[end - 1]
                s = p[end] - p[end - 1]
                limits[k] += 0.25 * (forces[end - 1] - limits[k])
                feed = np.sqrt(r @ r) - np.sqrt(s @ s) + (limits[k] - ref) * 0.00053
                feed = max(-0.00002, min(0.00002, feed))
                stat[3 + k] += feed
                local_len[k, 1] += feed
            for side in range(2):
                before = n[k]
                local_len[k, side] = refill(p, old, n, k, local_len[k, side], side == 0)
                if before != n[k]:
                    changed = True
            if not released:
                p[a + n[k]] = grip[k]
        if changed:
            edges, points, all_edges = indices(n, rest, w, released)
        for k in range(2):
            rest[k * N] = local_len[k, 0]
            rest[k * N + n[k] - 1] = local_len[k, 1]
        # The minimum is measured after the final collision sweep.
        f, inter, floor_count, mind, eps = solve(
            p,
            old,
            w,
            edges,
            points,
            rest,
            DT,
            MASS,
            EA,
            0.0008,
            mu,
            0.00038,
            iters,
            all_edges,
            grid,
            lip,
            u,
            h[5, 1],
        )
        if len(exchange):
            clearance = skin_gap(p, all_edges, grid)
            exchange[0, 2] = min(exchange[0, 2], clearance)
            if clearance < 0 or mind < 2 * RADIUS:
                print(
                    "negative substep",
                    tick,
                    "skin m",
                    clearance,
                    "self m",
                    mind - 2 * RADIUS,
                )
                raise ValueError("Negative flex thread gap at substep " + str(tick))
        forces[:] = f
        if not np.isfinite(eps + T + mind + f[0]):
            raise ValueError("Nonfinite dynamics")
        smallest = min(smallest, mind)
        strain = max(eps, strain)
        collisions += floor_count
        stat[1] = T
        stat[2] = inter
        stat[7] = length
    return smallest, strain, collisions


def from_running(bench, cfg=None):
    """Use the existing material and volume, never the standalone feeders."""
    return bench.thread.finish(bench, cfg)


class Tie:
    def __init__(
        self,
        holes,
        turn=-3.0,
        mu=0.40,
        pull=0.004,
        drag=0.00078,
        iters=36,
        stress=0.0,
        cinch=0.001,
    ):
        self.h = holes
        self.lip = profile(holes)
        self.port = holes.copy()
        self.grid = surface()[0]
        self.u = np.zeros(NY)
        self.v = self.u.copy()
        self.stat = np.zeros(8)
        self.stat[0] = self.stat[7] = route(
            holes, self.lip, self.u, self.port, self.v.copy()
        )
        root, grip = boundary(self.port, -PULL, turn)
        self.p = np.zeros((2 * N + 2 * (BRIDGES + 1), 3))
        L = np.linalg.norm(root - grip, axis=1)
        self.n = np.int64(np.round(L / DS))
        self.local_len = np.column_stack((L * 0 + DS, L - (self.n - 1) * DS))
        for k in range(2):
            a = k * N
            lens = np.r_[np.arange(self.n[k]) * DS, L[k]]
            self.p[a : a + self.n[k] + 1] = (
                root[k] + (grip[k] - root[k]) * (lens / L[k])[:, None]
            )
        self.old = self.p.copy()
        bridges(self.port, self.p, self.old)
        self.w = np.zeros(len(self.p))
        self.rest = self.w.copy()
        self.forces = self.w.copy()
        self.limits = np.zeros(2)
        self.ticks = 0
        self.params = (
            float(turn),
            float(mu),
            float(pull),
            float(drag),
            int(iters),
            float(stress),
            float(cinch),
        )
        self.length = self.stat[0] + L.sum()

    def advance(self, steps):
        stats = evolve(
            self.h,
            self.lip,
            self.grid,
            self.p,
            self.old,
            self.n,
            self.w,
            self.rest,
            self.u,
            self.v,
            self.port,
            self.stat,
            self.limits,
            self.forces,
            self.local_len,
            self.ticks,
            steps,
            *self.params,
            self.port[:0],
            self.port[:0],
            self.port[:0],
            1,
        )
        self.ticks += steps
        if self.reserve() < 0:
            raise ValueError("Thread supply exhausted")
        return stats

    def reserve(self):
        # The reset after unloading can return material to the same reel.
        return REEL_LENGTH - (self.length + self.stat[3:5].sum())

    def checked_advance(self, steps):
        """Stop on a resolved overlap. Preserve the last valid interactive state."""
        snapshot = {
            name: item.copy()
            for name, item in vars(self).items()
            if isinstance(item, np.ndarray) and name not in ("grid", "h", "lip")
        }
        tick = self.ticks
        try:
            result = self.advance(steps)
            if result[0] < 2 * RADIUS:
                raise ValueError("Resolved line contact intersects at this setting")
            return result
        except (ValueError, RuntimeError):
            self.ticks = tick
            for name, contents in snapshot.items():
                getattr(self, name)[:] = contents
            raise

    def gap(self):
        return (self.lip[:, 1] - self.lip[:, 0] - 2 * self.u)[MID - 3 : MID + 4 : 3]

    def balance(self):
        return (
            self.stat[0]
            + DS * (self.n.sum() - 4)
            + self.local_len.sum()
            - self.stat[3:5].sum()
            - self.length
        )
