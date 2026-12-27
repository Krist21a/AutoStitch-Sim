"""Scene-derived incised pad. The material law is a simulation hypothesis."""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation

from .needle import geometry
from .scene_geometry import Scene
from .sources import PORTABLE, SCENE, asset


# All working distances are metres. Rasterize the upper envelope of the actual
# contact mesh, including the floor and both inner faces of the incision.
STEP = 0.0001
XY = np.array([-0.045, -0.568])


@njit(cache=True)
def _raster(triangles, xy, step):
    z = np.full((901, 1001), -np.inf)
    for tri in triangles:
        a, b, c = tri[0], tri[1], tri[2]
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1.0e-15:
            continue
        lo = np.ceil((np.min(tri[:, 0]) - xy[0]) / step)
        hi = np.floor((np.max(tri[:, 0]) - xy[0]) / step)
        left = np.ceil((np.min(tri[:, 1]) - xy[1]) / step)
        right = np.floor((np.max(tri[:, 1]) - xy[1]) / step)
        for i in range(max(0, int(lo)), min(len(z), int(hi) + 1)):
            for j in range(max(0, int(left)), min(z.shape[1], int(right) + 1)):
                x = xy[0] + i * step - a[0]
                y = xy[1] + j * step - a[1]
                s = (x * v[1] - y * v[0]) / det
                t = (y * u[0] - x * u[1]) / det
                if min(s, t, 1 - s - t) >= -1.0e-9:
                    z[i, j] = max(z[i, j], a[2] + s * u[2] + t * v[2])
    return z


@lru_cache(None)
def surface():
    if PORTABLE:
        from .portable import arrays

        return arrays("surface", "wound")
    scene = Scene(asset(SCENE).read_bytes())
    name = "Phantom_contact_surface"
    (part,) = scene.parts(name)
    T = scene.world(name) @ part["frame"]
    v = part["vertices"] @ T[:3, :3].T + T[:3, 3]
    grid = _raster(v[part["faces"]], XY, STEP)
    if not np.isfinite(grid).all():
        raise ValueError("Incomplete pad mesh")
    return grid, scene.world("Wound_R2")[:3, 3]


def height(xy):
    grid = surface()[0]
    x, y = np.moveaxis((np.asarray(xy) - XY) / STEP, -1, 0)
    i, j = x.astype(int), y.astype(int)
    if np.any((i < 0) | (i >= grid.shape[0] - 1) | (j < 0) | (j >= grid.shape[1] - 1)):
        raise ValueError("Point outside working area")
    a, b = x - i, y - j
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, j + 1]) + a * (
        (1 - b) * grid[i + 1, j] + b * grid[i + 1, j + 1]
    )


def rows():
    """Select three cross sections near Wound_R2; centre each on the groove."""
    ref = surface()[1]
    result = []
    for y in ref[1] + np.array([-0.005, 0.002, 0.009]):
        x = np.arange(-0.012, 0.012, STEP)
        z = height(np.column_stack((x, np.full_like(x, y))))
        gap = x[z < ref[2] - 0.003]
        if len(gap) < 10 or np.max(np.diff(gap)) > 1.1 * STEP:
            raise ValueError("No unique incision")
        mid = (gap[0] + gap[-1]) / 2
        level = height([[mid - 0.0073, y], [mid + 0.0073, y]]).mean()
        result.append([mid, y, level + 0.00885])
    return np.array(result)


def endpoints(pose):
    return pose[:3] + Rotation.from_quat(np.roll(pose[3:], -1)).apply(
        geometry()[2][[0, -1]]
    )


class Wound:
    """Track all material transitions, with no phase or goal input."""

    def __init__(self):
        self.tip, self.tail = [], []
        self.paths = []
        self.last = None
        self.last_depth = None
        self.load = np.zeros(6)
        self.fault = ""
        self.tension = 0.0
        self.max_depth = 0.0
        self.tip_force = np.zeros(3)
        self.tip_drag = 0.00085
        self.tip_k = 2.0

    def levels(self, points):
        return height(points)

    def normal_depth(self, point, depth):
        return depth

    def step(self, pose, dt):
        ends = endpoints(pose)
        depth = self.levels(ends[:, :2]) - ends[:, 2]
        self.max_depth = max(self.max_depth, depth[0])
        if self.last is not None:
            for k, events in enumerate((self.tip, self.tail)):
                d, e = self.last_depth[k], depth[k]
                if (d > 0) == (e > 0):
                    continue
                a = self.last[k] + d / (d - e) * (ends[k] - self.last[k])
                if (e > 0) != (len(events) % 2 == 0):
                    self.fault = "Unexpected crossing direction"
                if k and (
                    len(events) >= len(self.tip)
                    or np.linalg.norm(self.tip[len(events)] - a) > 0.001
                ):
                    self.fault = "Tail missed channel"
                events.append(a)
                if k:
                    if len(events) % 4 == 1:
                        self.paths.append([a])
                    else:
                        self.paths[-1].append(a)
            if (
                len(self.tail) % 4
                and np.linalg.norm(ends[1] - self.paths[-1][-1]) > 0.00065
            ):
                self.paths[-1].append(ends[1].copy())
            # A saturating normal spring on penetration and tangential
            # resistance along the actual tip velocity, then a sliding thread.
            v = (ends - self.last) / dt
            forces = np.zeros((2, 3))
            if depth[0] > 0:
                forces[0] = (
                    -min(
                        self.tip_drag, self.tip_k * self.normal_depth(ends[0], depth[0])
                    )
                    * v[0]
                    / max(0.0006, np.linalg.norm(v[0]))
                )
            self.tip_force[:] = forces[0]
            if self.tail:
                u = self.tail[-1] - ends[1]
                self.tension = min(0.0002, 0.008 * np.linalg.norm(u))
                forces[1] = self.tension * u / max(1.0e-8, np.linalg.norm(u))
            self.load[:3] = forces.sum(0)
            self.load[3:] = np.cross(ends - pose[:3], forces).sum(0)
        self.last, self.last_depth = ends, depth

    def metrics(self):
        return dict(
            tip=len(self.tip),
            tail=len(self.tail),
            complete=len(self.tail) // 4,
            depth_mm=float(self.last_depth[0] * 1000),
            tension_mN=1000 * self.tension,
        )


def bridge(a, b, radius, free):
    """Quasi-static fed span. Keep exterior line above the sampled surface."""
    u = np.linspace(0.0, 1.0, 27)[:, None]
    line = a + u * (b - a)
    sag = min(0.003, 0.14 * np.linalg.norm(b - a)) if free else 0.00035
    line[:, 2] -= (4 * u * (1 - u) * sag).ravel()
    floor = height(line[:, :2]) + radius
    line[:, 2] = np.maximum(line[:, 2], floor)
    # Pull tight across the groove instead of following its concave floor.
    for _ in range(6):
        line[1:-1, 2] = np.maximum(line[1:-1, 2], (line[:-2, 2] + line[2:, 2]) * 0.5)
    line[0], line[-1] = a, b
    return line


def line_nodes(pad, anchor, radius):
    pieces = []
    source = anchor
    for i, track in enumerate(pad.paths):
        pieces.extend((bridge(source, track[0], radius, False)[:-1], np.array(track)))
        source = track[-1]
    if len(pad.tail) % 4:
        pieces.append(pad.last[1:])
    else:
        pieces.append(bridge(source, pad.last[1], radius, True))
    p = np.vstack(pieces)
    return p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1.0e-9]]
