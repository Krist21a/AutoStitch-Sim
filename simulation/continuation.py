"""Continuation of a live RunningThread, with no S8 reset or refill."""

import numpy as np
import yaml
from numba import njit
from scipy.spatial.transform import Rotation

from .closure import profile
from .filament import candidates, contact, integrate, nearest, stretch
from .needle import jaw_poses
from .running_thread import MASS, PITCH, RADIUS, REEL_LENGTH, SKIN
from .sources import ROOT
from .suture_contact import floor, seat, tools
from .thread_contact import boxes, lining, pinch_corner
from .wound import endpoints


def parameters():
    return yaml.safe_load((ROOT / "configs/finish.yaml").read_text(encoding="utf-8"))


def frames(b):
    # World frames of the two pad boxes of each instrument.
    a = jaw_poses(b)
    r = Rotation.from_quat(np.roll(a[:, 3:], -1, axis=1)).as_matrix()
    size = b.experiment["pad_half_size_m"]
    offset = np.array(
        [
            [sign * size[0], b.experiment["pad_center_y_m"], 0.0]
            for sign in (-1, 1, -1, 1)
        ]
    )
    return np.concatenate(
        (
            (a[:, :3] + np.einsum("ijk,ik->ij", r, offset))[:, None, :],
            r.transpose(0, 2, 1),
        ),
        axis=1,
    )


def arc(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


@njit(cache=True)
def transport(p, rest, bounds, natural, lengths, ea, drag, mobility, h, sticking):
    # Finite-volume material transport at the six eyelets. A positive flux
    # transfers rest length from the buried path into the exposed run. Keep
    # cells on the far side of a sticking patch out of the transport volume.
    for k in range(3):
        for side in range(2):
            a, b = bounds[k + side]
            if side == 0:
                for j in range(b - 1, a, -1):
                    if sticking[j]:
                        a = j
                        break
            else:
                for j in range(a + 1, b):
                    if sticking[j]:
                        b = j
                        break
            free = rest[a:b].sum()
            # Energy release rate for the exact ALE rest change below.
            # A single end multiplier ignores distributed skin friction and
            # can keep withdrawing rest from an already stretched bridge.
            energy = 0.0
            for j in range(a, b):
                dx = p[j + 1, 0] - p[j, 0]
                dy = p[j + 1, 1] - p[j, 1]
                dz = p[j + 1, 2] - p[j, 2]
                energy += (dx * dx + dy * dy + dz * dz) / rest[j]
            exterior = 0.5 * ea * max(0.0, energy / free - 1.0)
            core = 0.5 * ea * max(0.0, (lengths[k] / natural[k]) ** 2 - 1.0)
            diff = exterior - core
            # Linearised series compliance implicit in the slip velocity.
            gain = h * mobility
            ds = (
                gain
                * np.sign(diff)
                * max(0.0, abs(diff) - drag)
                / (1 + gain * ea * (1 / free + 1 / natural[k]))
            )
            if natural[k] - ds <= 0 or free + ds <= 0:
                raise ValueError("Thread withdrawn through portal")
            natural[k] -= ds
            rest[a:b] *= 1 + ds / free


@njit(cache=True)
def advance(
    p,
    old,
    w,
    rest,
    edges,
    bounds,
    count,
    target,
    radii,
    grid,
    high,
    last,
    goal,
    size,
    steps,
    h,
    ea,
    ei,
    mu,
    jaw_mu,
    layer,
    patch,
    iters,
    natural,
    lengths,
    drag,
    mobility,
    joined,
):
    # Finite jaw segments use the face and edge separating axes.
    points = np.arange(count)
    work = np.zeros_like(p)
    lag = np.zeros_like(w)
    diag = np.zeros_like(w)
    rhs = np.zeros_like(w)
    sub = np.zeros_like(w)
    pairs = np.empty((len(w) * 16, 2), np.int64)
    mass_h2 = MASS / h**2
    bend = ei / (mass_h2 * PITCH**3)
    if bend > 0.12:
        raise ValueError("Unstable explicit bending step")
    tactile = np.zeros((2, 5))
    pressure = np.zeros_like(tactile)
    accum = np.zeros((2, count, 3))
    hits = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    axial = np.zeros_like(w)
    traction = np.zeros((4, 2, 3))
    internal = np.zeros(3)
    # Eliminate most of the stretch/traction conditioning disparity at a
    # compressed lining. Use a diagonal contact preconditioner and undo
    # its added inertia in the outer residual at every iteration.
    metric = w.copy()
    prev = last.copy()
    jaw_gap = 1.0
    anchor = count - 1 if joined else -1
    sticking = np.zeros(count, np.bool_)
    for step in range(steps):
        lag.fill(0.0)
        accum.fill(0.0)
        f = last + ((step + 1) / steps) * (goal - last)
        integrate(p, old, w, edges, rest, points, h, np.exp(-85 * h), bend, work)
        for i in range(len(p)):
            if w[i] == 0:
                for j in range(3):
                    old[i, j] = p[i, j]
                    p[i, j] += (target[i, j] - p[i, j]) / (steps - step)
        for k in range(3):
            for i in (bounds[k, 1], bounds[k + 1, 0]):
                p[i, 2] = max(p[i, 2], seat(grid, p[i, 0], p[i, 1]))
        metric[:] = w
        for i in range(count):
            if sticking[i]:
                metric[i] = w[i] * mass_h2 / (mass_h2 + ea / PITCH)
            elif (i > 0 and sticking[i - 1]) or (i + 1 < count and sticking[i + 1]):
                metric[i] = w[i] * mass_h2 / (mass_h2 + 0.15 * ea / PITCH)
        previous = p.copy()
        n = candidates(p, edges, 2 * SKIN + 0.00015, pairs)
        for it in range(iters):
            if it > 0:
                for i in range(count):
                    if metric[i] != w[i]:
                        for j in range(3):
                            inc = (p[i, j] - previous[i, j]) * (1.0 - metric[i])
                            previous[i, j] = p[i, j]
                            p[i, j] += inc
            # A Newton stretch update cannot jump across the narrow end
            # of a leaf. Backtrack both the primal and dual increments.
            x0 = p.copy()
            l0 = lag.copy()
            stretch(p, metric, edges, rest, lag, mass_h2 / ea, work, diag, rhs, sub)
            maximum = 0.0
            for i in range(count):
                for j in range(3):
                    maximum = max(maximum, abs(p[i, j] - x0[i, j]))
            if maximum > 0.000050:
                fraction = 0.000050 / maximum
                for i in range(count):
                    lag[i] = l0[i] + fraction * (lag[i] - l0[i])
                    for j in range(3):
                        p[i, j] = x0[i, j] + fraction * (p[i, j] - x0[i, j])
            lining(
                p,
                old,
                metric,
                count,
                f,
                prev,
                size,
                layer,
                patch,
                jaw_mu,
                mass_h2,
                accum,
                pressure,
            )
            boxes(p, metric, edges, count, f, size, False)
            if it % 3 == 2 or it == iters - 1:
                hits[0] += floor(p, old, w, edges, grid, False, high)[0]
                tools(p, old, w, edges, count, radii, anchor, False, hits, 4)
            hits[1] += contact(p, old, w, pairs, n, 2 * SKIN, mu)
        for sweep in range(80):
            gap = floor(p, old, w, edges, grid, True, high)[1]
            jaw = boxes(p, w, edges, count, f, size, True)
            n = candidates(p, edges, 2 * SKIN, pairs)
            selfgap = 1.0
            for k in range(n):
                selfgap = min(
                    selfgap, nearest(p, pairs[k, 0], pairs[k, 1])[5] - 2 * RADIUS
                )
            if min(jaw, gap, selfgap) >= 0 or sweep == 79:
                break
            if jaw < 0:
                pinch_corner(p, w, edges, f, size)
            boxes(p, w, edges, count, f, size, False)
            hits[0] += floor(p, old, w, edges, grid, False, high)[0]
            contact(p, old, w, pairs, n, 2 * SKIN, 0.0)
        hits[4] = min(hits[4], gap)
        hits[5] = min(hits[5], selfgap)
        jaw_gap = min(jaw_gap, jaw)
        tools(p, old, w, edges, count, radii, anchor, True, hits, 4)
        for i in edges:
            x, y, z = (
                p[i + 1, 0] - p[i, 0],
                p[i + 1, 1] - p[i, 1],
                p[i + 1, 2] - p[i, 2],
            )
            strain = np.sqrt(x * x + y * y + z * z) / rest[i] - 1
            axial[i] = max(0.0, -lag[i] * mass_h2)
            hits[8] = max(hits[8], abs(strain))
        for k in range(4):
            a, b = bounds[k]
            for side in range(2):
                i = a if side == 0 else b
                j = i + 1 if side == 0 else i - 1
                v = p[j] - p[i]
                traction[k, side] += (
                    axial[min(i, j)] * v / (max(1.0e-12, np.sqrt(v @ v)) * steps)
                )
        for i in range(count):
            sticking[i] = False
            for k in range(2):
                if accum[k, i] @ accum[k, i] > 1e-14:
                    sticking[i] = True
        for k in range(3):
            strain = max(0.0, lengths[k] / natural[k] - 1.0)
            hits[8] = max(hits[8], strain)
            internal[k] += ea * strain / steps
        if min(jaw_gap, hits[4:8].min()) < 0:
            raise ValueError(
                "Negative resolved gap (pad,self,tool,needle,jaws)",
                gap,
                selfgap,
                hits[6],
                hits[7],
                jaw_gap,
            )
        transport(p, rest, bounds, natural, lengths, ea, drag, mobility, h, sticking)
        tactile += pressure / steps
        prev = f
    return hits, jaw_gap, tactile, traction, internal, axial


class Continuation:
    """Own no new material. Views of the four S7 runs plus three measured tracts."""

    def __init__(self, b, cfg=None):
        self.b = b
        self.cfg = c = parameters() if cfg is None else cfg.copy()
        t, pad = b.thread, b.pad
        if (
            not b.finishing
            or pad.fault
            or len(pad.tail) != 12
            or len(t.spans) != 4
            or t.open_span != 3
        ):
            raise ValueError("Expected a complete three-pass filament")
        # Synchronise derived rigid-body frames after the last mj_step.
        # A restored checkpoint has already run mj_forward. In particular
        # the moment arm must use the current wire COM in both modes.
        import mujoco as mj

        mj.mj_forward(b.needle.m, b.needle.d)
        self.soft = pad.soft
        if c.get("log_compression", False):
            self.soft.log_compression = True
        self.grid_ceiling = float(self.soft.grid.max()) + SKIN
        self.thread = t
        self.h = c["dt_s"]
        self.starts = np.cumsum([0] + [len(q) for q, _, _ in t.spans])
        self.n = int(self.starts[-1])
        self.bounds = np.column_stack((self.starts[:-1], self.starts[1:] - 1))
        # Paired capsule entries p8,p9 and all 24 needle segments. The
        # outer 1.5mm clearance envelopes of p10 are still used by Servo;
        # only the filament uses the actual separate rectangular leaves.
        self.which = np.r_[0, 1, 4, 5, 8:32]
        self.radii = t.radii[self.which]
        self.p = np.vstack(
            [q for q, _, _ in t.spans]
            + [t.caps.reshape(-1, 2, 3)[self.which].reshape(-1, 3)]
        )
        self.old = np.vstack([q for _, q, _ in t.spans] + [self.p[self.n :]])
        self.w = np.zeros(len(self.p))
        self.rest = np.zeros(len(self.p))
        for k, (a, z) in enumerate(self.bounds):
            self.rest[a:z] = t.spans[k][2] / (z - a)
            self.w[a + 1 : z] = 1.0
            t.spans[k] = (self.p[a : z + 1], self.old[a : z + 1], t.spans[k][2])
        self.edges = np.flatnonzero(self.rest)
        self.holes = np.asarray(pad.tail)
        self.mapping = self.soft.map(self.holes, current=True)
        if not np.allclose(self.mapping[1].sum(axis=1), 1.0):
            raise ValueError("Missing material coordinates")
        self.base = self.soft.displacement(self.mapping)
        self.patch = self.traction_patch()
        self.collar = self.p[self.bounds.ravel()[1:-1]].copy()
        self.indices = np.array([0, 3, 4, 7, 8, 11])
        self.paths = []
        self.phi = []
        for k, path in enumerate(pad.paths):
            q = np.asarray(path)
            self.paths.append(q)
            ids = [
                np.linalg.norm(q - u, axis=1).argmin()
                for u in self.holes[4 * k : 4 * k + 4]
            ]
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            if min(np.diff(ids)) <= 0:
                raise ValueError("Nonmonotone needle tract")
            self.phi.append(
                np.column_stack([np.interp(s, s[ids], v) for v in np.eye(4)])
            )
        self.port = self.holes.copy()
        self.load = np.zeros_like(self.port)
        self.natural = self.geometry(self.p.copy())
        self.initial = self.natural.copy()
        self.reserve = t.available
        self.budget = self.rest.sum() + self.natural.sum()
        self.sleeves = np.linalg.norm(self.p[0] - b.anchor) + np.linalg.norm(
            self.p[self.n - 1] - pad.last[1]
        )
        if abs(self.budget + self.sleeves + self.reserve - REEL_LENGTH) > 1e-10:
            raise ValueError("Unaccounted length at transfer")
        self.last = np.ascontiguousarray(frames(b))
        self.size = np.asarray(b.experiment["pad_half_size_m"])
        self.joined = True
        self.cleated = True
        self.tactile = np.zeros((2, 5))
        self.peaks = np.zeros(2)
        self.ticks = 0
        self.jaw_gap = np.inf
        self.time = 0.0
        self.external = 0.0
        self.traction = np.zeros((4, 2, 3))
        self.internal = np.zeros(3)
        lip = profile(self.holes)
        self.markers = np.array(
            [
                [lip[j, k], self.holes[5, 1] + (j - 10) * 0.007 / 3, 0.0]
                for j in (7, 10, 13)
                for k in (0, 1)
            ]
        )
        self.gauges = self.soft.map(self.markers)
        self.fault = ""

    @property
    def docked(self):
        return any(n.startswith("stand_tray") for n in self.b.needle.support)

    def gap(self):
        xyz = self.markers + self.soft.displacement(self.gauges)
        return xyz[1::2, 0] - xyz[::2, 0]

    def traction_patch(self):
        # Constant resultant, split over the adjacent top triangles rather
        # than concentrating it at one inner eyelet. Three stations, each
        # carrying a complete ±F/2 pair. Never react on the fixed outer rail.
        pts = []
        unit_load = []
        for center in (4, 6, 8):
            for bank, sign in ((0, -1.0), (1, 1.0)):
                for j, wy in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                    for i, wx in ((0, 0.25), (1, 0.5), (2, 0.25)):
                        pts.append(self.soft.ref[bank, center + j, i, -1])
                        unit_load.append([sign * 0.5 * wx * wy, 0.0, 0.0])
        mapping = self.soft.map(np.asarray(pts))
        if not np.allclose(mapping[1].sum(axis=1), 1.0):
            raise ValueError("Missing loading patch")
        return tuple(
            np.vstack(pair) for pair in zip(self.mapping, mapping)
        ), np.asarray(unit_load)

    def advance_pad(self, dt):
        if self.external and self.cfg.get("distributed", False):
            mapping, unit_load = self.patch
            self.soft.advance(
                mapping, np.vstack((self.load, self.external * unit_load)), dt
            )
        else:
            self.soft.advance(self.mapping, self.load, dt)

    def geometry(self, target):
        delta = self.soft.displacement(self.mapping) - self.base
        self.port[:] = self.holes + delta
        collar = self.collar + delta[self.indices]
        for a in collar:
            a[2] = max(a[2], seat(self.soft.grid, a[0], a[1]))
        target[self.bounds.ravel()[1:-1]] = collar
        self.curves = []
        self.grad = np.zeros((12, 3))
        lengths = np.empty(3)
        for i in range(3):
            sl = slice(4 * i, 4 * i + 4)
            q = self.paths[i] + self.phi[i] @ delta[sl]
            self.curves.append(q)
            v = np.diff(q, axis=0)
            l = np.linalg.norm(v, axis=1)
            if l.min() < 1.0e-10:
                raise ValueError("Collapsed tissue path")
            self.grad[sl] = -np.diff(self.phi[i], axis=0).T @ (v / l[:, None])
            lengths[i] = (
                l.sum()
                + np.linalg.norm(collar[2 * i : 2 * i + 2] - q[[0, -1]], axis=1).sum()
            )
        return lengths

    def release(self, end):
        if min(self.tactile[end, :2]) <= 0:
            raise ValueError("Release requires two loaded faces")
        # Opening the cleat or disengaging the swage changes only an endpoint
        # boundary condition. No point is snapped to the grasping tool.
        if end == self.b.driver:
            self.cleated = False
            self.w[0] = 1.0
        else:
            self.joined = False
            self.w[self.n - 1] = 1.0
            self.b.pad.load[:] = 0.0

    def _solve(self, target, next_frames, lengths, steps):
        c = self.cfg
        return advance(
            self.p,
            self.old,
            self.w,
            self.rest,
            self.edges,
            self.bounds,
            self.n,
            target,
            self.radii,
            self.soft.grid,
            self.grid_ceiling + max(0.0, float(self.soft.delta[:, :, 2].max())),
            self.last,
            next_frames,
            self.size,
            steps,
            self.h,
            c["ea_n"],
            c["ei_nm2"],
            c["self_mu"],
            c["lining_mu"],
            c["lining_m"],
            c["patch_n_m"],
            c["iterations"],
            self.natural,
            lengths,
            c["channel_drag_n"],
            c["mobility_m_ns"],
            self.joined,
        )

    def warm_contact(self):
        """Load the JIT kernels with zero physical substeps before accepting input."""
        self._solve(self.p.copy(), self.last.copy(), self.natural.copy(), 0)
        if self.cfg.get("log_compression", False):
            from .bulk import bulk_force

            s = self.soft
            x = s.nodes.reshape(-1, 3)
            bulk_force(x, s.cells, s.det, 0.0, np.zeros_like(x))

    def step(self, dt):
        b, t = self.b, self.thread
        steps = round(dt / self.h)
        if steps < 1 or abs(dt - steps * self.h) > 1e-12:
            raise ValueError("Non-integral filament interval")
        if not self.ticks:
            # S7 saves Verlet history at its actual 2ms substep.
            self.old[: self.n] = self.p[: self.n] - (
                self.p[: self.n] - self.old[: self.n]
            ) * (self.h / 0.002)
        n = b.needle
        load = b.pad.load.copy()
        load[3:] += np.cross(n.pose[:3] - n.d.body("wire").xipos, load[:3])
        n.d.xfrc_applied[n.m.body("wire").id] = load
        n.advance(jaw_poses(b), dt)
        b.show_needle()
        b.pad.last = endpoints(n.pose)
        target = self.p.copy()
        if self.joined:
            target[self.n - 1] = b.pad.last[1]
        caps = []
        for obj, ids in zip((b, n), t.ids):
            center = obj.d.geom_xpos[ids]
            v = obj.d.geom_xmat[ids, 2::3] * obj.m.geom_size[ids, 1:2]
            caps.append(np.stack((center - v, center + v), axis=1))
        cap = np.vstack(caps)
        t.caps = cap.reshape(-1, 3)
        target[self.n :] = cap[self.which].reshape(-1, 3)
        goal = frames(b)
        # Exchange tractions at <=2 ms. Both the actual jaw poses and
        # prescribed collision segments are interpolated over this interval.
        previous_caps = self.p[self.n :].copy()
        initial = self.last.copy()
        full_target = target.copy()
        stats = np.zeros(10)
        stats[4:8] = 1.0
        jaw = 1.0
        sensors = np.zeros((2, 5))
        count = round(dt / 0.002)
        if count < 1 or steps % count:
            raise ValueError("Incompatible traction exchange")
        for sub in range(count):
            self.advance_pad(dt / count)
            u = (sub + 1) / count
            target[self.n :] = previous_caps + u * (
                full_target[self.n :] - previous_caps
            )
            if self.joined:
                target[self.n - 1] = self.p[self.n - 1] + (
                    full_target[self.n - 1] - self.p[self.n - 1]
                ) / (count - sub)
            next_frames = initial + u * (goal - initial)
            lengths = self.geometry(target)
            values = self._solve(target, next_frames, lengths, steps // count)
            (
                t.stats,
                self.jaw_gap,
                self.tactile,
                self.traction,
                self.internal,
                self.axial,
            ) = values
            if (
                not np.isfinite(self.p).all()
                or abs(self.rest.sum() + self.natural.sum() - self.budget) > 1.0e-10
            ):
                raise ValueError("Material balance or nonfinite state")
            self.last = next_frames
            self.peaks = np.maximum(self.peaks, self.tactile[:, :2].min(axis=1))
            self.load[:] = self.grad * np.repeat(self.internal, 4)[:, None]
            self.load[self.indices] += self.traction.reshape(-1, 3)[1:-1]
            opening = (
                0.0
                if self.cfg.get("distributed", False)
                else np.sign(self.holes[1::4, 0] - self.holes[2::4, 0])
                * self.external
                * 0.5
            )
            self.load[1::4, 0] += opening
            self.load[2::4, 0] -= opening
            stats[:4] += t.stats[:4]
            stats[4:8] = np.minimum(stats[4:8], t.stats[4:8])
            stats[8] = max(stats[8], t.stats[8])
            jaw = min(jaw, self.jaw_gap)
            sensors += self.tactile / count
        t.stats = stats
        self.jaw_gap = jaw
        self.tactile = sensors
        b.pad.tension = np.linalg.norm(self.traction[-1, 1]) if self.joined else 0.0
        if self.joined:
            force = self.traction[-1, 1]
            b.pad.load[:3] = force
            b.pad.load[3:] = np.cross(b.pad.last[1] - n.pose[:3], force)
        self.ticks += steps
        self.time += dt
        pieces = []
        for k, (a, z) in enumerate(self.bounds):
            t.spans[k] = (self.p[a : z + 1], self.old[a : z + 1], self.rest[a:z].sum())
            pieces.append(self.p[a : z + 1])
            if k < 3:
                pieces.append(self.curves[k])
        t.line = np.vstack(pieces)
        b.skin.update(self.soft)
        b.draw_material()
        b.d.geom_xpos[b.holes] = np.asarray(b.pad.tip) + (self.port - self.holes)
