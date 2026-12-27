"""Sliding S8 material coupled by virtual work to two 3D flexible banks."""

import numpy as np

from .closure import SEAT
from .flexpad import FlexPad
from .tie import DT, N, Tie, bridges, evolve, support_bridges


def channel(port, collars):
    """Return channel length and minus its spatial gradient at each portal.

    A collar moves with its material point. The short upright guide has
    constant length. Both cross-stitch spans connect the collar tops.
    """
    segments = np.diff(port, axis=0)
    segments[[3, 7]] = collars[[4, 8]] - collars[[3, 7]]
    lens = np.linalg.norm(segments, axis=1)
    if np.min(lens) < 1e-9:
        raise ValueError("Collapsed material channel")
    tangents = segments / lens[:, None]
    force = np.zeros_like(port)
    force[:-1] += tangents
    force[1:] -= tangents
    outer = [0, 3, 4, 7, 8, 11]
    length = lens.sum() + (collars[outer, 2] - port[outer, 2]).sum()
    return length, force


class FlexTie(Tie):
    def __init__(self, holes, **params):
        super().__init__(holes, **params)
        self.soft = FlexPad()
        # These two exposed bridges are straight, inextensible contact
        # boundaries. Partition them at the standing thread's length scale.
        # All finite segments and all their non-neighbours remain in the solve.
        parts = 14
        for name in ("p", "old", "w", "rest", "forces"):
            setattr(self, name, getattr(self, name)[: 2 * N + 2 * (parts + 1)].copy())
        bridges(self.port, self.p, self.old)
        self.old[:] = self.p
        self.grid = self.soft.grid
        self.mapping = self.soft.map(holes)
        self.collars = holes.copy()
        self.collars[:, 2] = SEAT
        self.previous = self.collars.copy()
        self.bridge_points = np.zeros((2 * (parts - 1), 3))
        self.bridge_force = np.zeros_like(self.bridge_points)
        self.bridge_load = np.zeros_like(self.bridge_points)
        self.load = np.zeros_like(holes)
        self.interval = self.soft.cfg["tie_exchange_steps"]
        self.impulse = np.zeros((3, 3))
        self.impulse[0, 2] = 1.0
        self.least_skin = np.inf
        # Reference markers at the same z-cut and longitudinal coordinates
        # as the original measurement. The two sides are independent.
        self.markers = np.array(
            [
                [self.lip[j, k], holes[5, 1] + (j - 10) * 0.007 / 3, 0.0]
                for j in (7, 10, 13)
                for k in (0, 1)
            ]
        )
        self.gauges = self.soft.map(self.markers)
        if not np.allclose(self.mapping[1].sum(axis=1), 1):
            raise ValueError("Port outside the deformable zone")

    def gap(self):
        xyz = self.markers + self.soft.displacement(self.gauges)
        return xyz[1::2, 0] - xyz[::2, 0]

    def _step_pad(self):
        # Partitioned integration. Reactions from the last complete interval
        # advance the volume before the next set of thread contact solves.
        if self.bridge_load.any():
            extra = self.soft.map(self.bridge_points, current=True)
            mapping = tuple(np.vstack(p) for p in zip(self.mapping, extra, strict=True))
            loads = np.vstack((self.load, self.bridge_load))
        else:
            mapping, loads = self.mapping, self.load
        self.soft.advance(mapping, loads, self.interval * DT)
        shift = self.soft.displacement(self.mapping)
        self.port[:] = self.h + shift
        self.collars[:] = self.port
        self.collars[:, 2] = SEAT + shift[:, 2]
        self.stat[7], self.traction = channel(self.port, self.collars)
        # Same obstacle solve as at filament substeps. The extra path length
        # changes channel tension. Opposite tangent jumps act on the volume.
        path = np.empty_like(self.p)
        bridges(self.collars, path, np.empty_like(path), self.collars)
        self.bridge_force[:] = 0
        if support_bridges(path, self.grid):
            n = len(path) // 2 - N - 1
            for k in range(2):
                i = 2 * N + k * (n + 1)
                j = 3 + 4 * k
                curve = path[i : i + n + 1]
                chord = curve[-1] - curve[0]
                span = np.linalg.norm(chord)
                lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
                directions = np.diff(curve, axis=0) / lengths[:, None]
                self.stat[7] += lengths.sum() - span
                self.traction[j] += directions[0] - chord / span
                self.traction[j + 1] -= directions[-1] - chord / span
                sl = slice(k * (n - 1), (k + 1) * (n - 1))
                self.bridge_points[sl] = curve[1:-1]
                self.bridge_force[sl] = np.diff(directions, axis=0)
        self.impulse[:] = 0.0
        self.impulse[0, 2] = 1.0

    def advance(self, steps):
        smallest, strain, contacts = 1.0, 0.0, 0
        self.least_skin = np.inf
        while steps:
            at = self.ticks % self.interval
            if at == 0:
                self._step_pad()
            count = min(self.interval - at, steps)
            md, eps, hit = evolve(
                self.h,
                self.lip[:0],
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
                count,
                *self.params,
                self.collars,
                self.impulse,
                self.previous,
                self.interval,
            )
            self.ticks += count
            steps -= count
            if self.ticks % self.interval == 0:
                mean = self.impulse / self.interval
                self.load[:] = mean[0, 0] * self.traction
                self.bridge_load[:] = mean[0, 0] * self.bridge_force
                self.load[11] += mean[1]
                self.load[0] += mean[2]
                # Split a prescribed opening load equally between the banks.
                self.load[1::4, 0] += (
                    np.sign(self.h[1::4, 0] - self.h[2::4, 0]) * mean[0, 1] / 2
                )
                self.load[2::4, 0] -= (
                    np.sign(self.h[1::4, 0] - self.h[2::4, 0]) * mean[0, 1] / 2
                )
            smallest = min(smallest, md)
            self.least_skin = min(self.least_skin, self.impulse[0, 2])
            strain = max(strain, eps)
            contacts += hit
        if self.reserve() < 0:
            raise ValueError("Thread supply exhausted")
        return smallest, strain, contacts

    def checked_advance(self, steps):
        """Roll back the FEM integration state together with the moving thread."""
        import mujoco as mj

        pad = self.soft
        spec = mj.mjtState.mjSTATE_INTEGRATION
        before = np.empty(mj.mj_stateSize(pad.m, spec))
        mj.mj_getState(pad.m, pad.d, before, spec)
        counters = pad.steps, pad.min_volume, pad.min_gap, self.least_skin
        try:
            return super().checked_advance(steps)
        except (ValueError, RuntimeError):
            mj.mj_setState(pad.m, pad.d, before, spec)
            mj.mj_forward(pad.m, pad.d)
            pad.steps, pad.min_volume, pad.min_gap, self.least_skin = counters
            pad.nodes[:] = pad.d.flexvert_xpos.reshape(pad.ref.shape)
            pad.disp[:] = pad.nodes - pad.ref
            pad.delta[:] = pad.disp.reshape(-1, 3)[pad.top]
            pad.raster()
            raise
