"""Two synthetic spring sheets and a discrete compliant suture for sandbox tests."""

import numpy as np
import yaml
from numba import njit
from scipy.spatial.transform import Rotation

from .needle import geometry
from .sources import ROOT

NX, NZ = 11, 17
COUNT = 33


@njit(cache=True)
def _filament(p, old, anchor, ds, h, weight, compliance, floor, holes):
    # Verlet prediction, fixed tail, axial XPBD constraints, frictional floor.
    x = p.copy()
    p[1:-1] += 0.985 * (p[1:-1] - old[1:-1])
    p[1:-1, 2] -= 9.81 * h * h
    old[:] = x
    p[0] = anchor
    lam = np.zeros(len(p) - 1)
    soft = compliance / (h * h)
    for it in range(14):
        for j in range(len(p) - 1):
            i = j if it % 2 == 0 else len(p) - 2 - j
            d = p[i + 1] - p[i]
            length = np.sqrt(d @ d)
            if length < 1e-12:
                continue
            w = weight if i > 0 else 0.0
            b = weight if i + 1 < len(p) - 1 else 0.0
            dl = (-(length - ds) - soft * lam[i]) / (w + b + soft)
            lam[i] += dl
            n = d * (dl / length)
            p[i] -= w * n
            p[i + 1] += b * n
        # A sliding eyelet constraint at a crossing, activated only after
        # the physical tail has followed the tip through that sheet.
        for hole in holes:
            if not np.isfinite(hole[0]) or p[0, 1] >= hole[1]:
                continue
            for j in range(len(p) - 1):
                if p[j, 1] <= hole[1] < p[j + 1, 1]:
                    u = (hole[1] - p[j, 1]) / (p[j + 1, 1] - p[j, 1])
                    a = (1 - u) if j > 0 else 0.0
                    b = u if j + 1 < len(p) - 1 else 0.0
                    denom = max(a * a + b * b, 0.05)
                    for k in (0, 2):
                        err = (1 - u) * p[j, k] + u * p[j + 1, k] - hole[k]
                        p[j, k] -= a * err / denom
                        p[j + 1, k] -= b * err / denom
                    break
        for j in range(1, len(p)):
            if p[j, 2] < floor:
                p[j, 2] = floor
                old[j, :2] += 0.16 * (p[j, :2] - old[j, :2])
    return (p[1] - p[0]) * (max(0.0, -lam[0]) / (ds * h * h))


class Training:
    def __init__(self, cfg=None):
        self.cfg = c = cfg or yaml.safe_load(
            (ROOT / "configs/training.yaml").read_text(encoding="utf-8")
        )
        self.planes = np.asarray(c["planes_y"])
        self.grid = np.zeros((2, NX, NZ, 3))
        self.grid[:, :, :, 0] = (
            c["center_xz"][0] + (np.arange(NX) - NX // 2)[:, None] * c["spacing"]
        )
        self.grid[:, :, :, 1] = self.planes[:, None, None]
        self.grid[:, :, :, 2] = (
            c["center_xz"][1] + (np.arange(NZ) - NZ // 2) * c["spacing"]
        )
        self.markers = geometry()[2]
        self.reset()

    def reset(self):
        self.y = np.zeros((2, NX, NZ))
        self.v = np.zeros_like(self.y)
        self.holes = np.full((2, 3), np.nan)
        self.tail_passed = np.zeros(2, bool)
        self.entered = np.zeros(2, bool)
        self.previous = None
        self.crossing_error = np.full(2, np.inf)
        self.force = np.zeros(2)
        self.peak = np.zeros(2)
        self.thread = None
        self.tension = 0.0
        self.load = np.zeros(6)
        self.last = None
        self.peak_deformation = 0.0

    def _sheet(self, tip, tail, h):
        c = self.cfg
        load = np.zeros_like(self.y)
        self.force.fill(0)
        coord = (tip[[0, 2]] - c["center_xz"]) / c["spacing"] + [NX // 2, NZ // 2]
        u, w = np.rint(coord).astype(int)
        prev_tip, prev_tail = (
            self.previous if self.previous is not None else (tip, tail)
        )
        self.previous = tip, tail
        for i, plane in enumerate(self.planes):
            if not np.isfinite(self.holes[i, 0]):
                if not (0 < u < NX - 1 and 0 < w < NZ - 1) or tip[1] >= plane:
                    self.entered[i] = False
                    continue
                if prev_tip[1] >= plane:
                    self.entered[i] = True
                if not self.entered[i]:
                    continue
                depth = plane + self.y[i, u, w] - tip[1]
                # A load develops only on approach from the front face.
                if depth <= 0 or depth > 0.002:
                    continue
                self.force[i] = min(c["contact_stiffness"] * depth, c["puncture_n"])
                load[i, u, w] -= self.force[i]
                if self.force[i] >= c["puncture_n"]:
                    self.holes[i] = [tip[0], plane, tip[2]]
            else:
                if prev_tail[1] >= plane > tail[1]:
                    t = (plane - prev_tail[1]) / (tail[1] - prev_tail[1])
                    crossing = prev_tail + t * (tail - prev_tail)
                    self.tail_passed[i] = (
                        np.linalg.norm(crossing - self.holes[i]) < c["tail_tolerance_m"]
                    )
                elif tail[1] >= plane:
                    self.tail_passed[i] = False
                if not self.tail_passed[i] and tip[1] < plane:
                    self.force[i] = c["drag_n"]
                    ix, iz = np.rint(
                        (self.holes[i, [0, 2]] - c["center_xz"]) / c["spacing"]
                    ).astype(int)
                    load[i, NX // 2 + ix, NZ // 2 + iz] -= self.force[i]
        mid = self.y[:, 1:-1, 1:-1]
        v = self.v[:, 1:-1, 1:-1]
        lap = (
            self.y[:, 2:, 1:-1]
            + self.y[:, :-2, 1:-1]
            + self.y[:, 1:-1, 2:]
            + self.y[:, 1:-1, :-2]
            - 4 * mid
        )
        v += (
            h
            * (
                c["edge_stiffness"] * lap
                - c["foundation"] * mid
                - c["damping"] * v
                + load[:, 1:-1, 1:-1]
            )
            / c["node_mass"]
        )
        mid += h * v
        self.peak = np.maximum(self.peak, self.force)
        self.peak_deformation = max(self.peak_deformation, np.max(abs(mid)))

    def step(self, pose, dt):
        c = self.cfg
        rot = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        points = self.markers[[0, -1]] @ rot.T + pose[:3]
        if self.last is None:
            self.last = points.copy()
            d = np.arange(COUNT) * c["thread_step"]
            drop = points[1, 2] - c["floor_z"]
            # Slack hairpin on the tray. Its far end is retained by a clip.
            run = np.maximum(0, d - drop)
            x = np.minimum(run, 0.016) - np.maximum(run - 0.032, 0)
            self.thread = points[1] + np.column_stack(
                (x, np.clip(run - 0.016, 0, 0.016), -np.minimum(drop, d))
            )
            self.old = self.thread.copy()
        n = round(dt / c["integration_dt"])
        if n < 1 or abs(n * c["integration_dt"] - dt) > 1e-9:
            raise ValueError("Non-integral material step")
        h = dt / n
        for i in range(1, n + 1):
            tip, tail = self.last + (points - self.last) * (i / n)
            self._sheet(tip, tail, h)
            tension = _filament(
                self.thread,
                self.old,
                tail,
                c["thread_step"],
                h,
                1 / c["thread_node_mass"],
                c["thread_compliance"],
                c["floor_z"],
                self.holes[self.tail_passed],
            )
        self.last = points
        self.crossing_error[:] = np.inf
        for i in np.flatnonzero(self.tail_passed):
            y = self.planes[i]
            p = self.thread
            ids = np.flatnonzero((p[:-1, 1] <= y) & (p[1:, 1] > y))
            if len(ids):
                j = ids[0]
                u = (y - p[j, 1]) / (p[j + 1, 1] - p[j, 1])
                self.crossing_error[i] = np.linalg.norm(
                    p[j] + u * (p[j + 1] - p[j]) - self.holes[i]
                )
        self.tension = np.linalg.norm(tension)
        self.load[:3] = tension + [0.0, self.force.sum(), 0.0]
        self.load[3:] = np.cross(tail - pose[:3], tension) + np.cross(
            tip - pose[:3], [0.0, self.force.sum(), 0.0]
        )
        if (
            not np.isfinite(self.load).all()
            or self.tension > 0.02
            or self.peak_deformation > 0.005
        ):
            raise ValueError("Material solver outside provisional range")

    @property
    def threaded(self):
        return self.tail_passed & (self.crossing_error < self.cfg["thread_radius"])

    def metrics(self):
        return dict(
            punctures=np.isfinite(self.holes[:, 0]).tolist(),
            tail_passed=self.tail_passed.tolist(),
            threaded=self.threaded.tolist(),
            crossing_mm=[
                e * 1000 if np.isfinite(e) else None for e in self.crossing_error
            ],
            holes=[p.tolist() if np.isfinite(p).all() else None for p in self.holes],
            deflection_mm=float(np.max(abs(self.y)) * 1000),
            peak_deflection_mm=float(self.peak_deformation * 1000),
            resistance_mN=(self.force * 1000).tolist(),
            peak_mN=(self.peak * 1000).tolist(),
            tension_mN=self.tension * 1000,
        )
