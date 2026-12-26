"""Optical visibility of four distal mesh samples, independent of the TCP sites."""

import mujoco as mj
import numpy as np

from .scene_geometry import EYES


class JawVisibility:
    def __init__(self, b):
        self.ids = []
        local = []
        for side in "LR":
            for j in "12":
                name = side + "tip_006_" + j
                g = b.m.geom(name)
                mesh = g.dataid[0]
                start = b.m.mesh_vertadr[mesh]
                vertices = b.m.mesh_vert[start : start + b.m.mesh_vertnum[mesh]]
                # Recover the leaf's +Y distal direction after mesh recentering.
                leaf = b.d.body(side + "leaf" + j)
                surface = b.d.geom(name)
                y = vertices @ (
                    surface.xmat.reshape(3, 3).T @ leaf.xmat.reshape(3, 3)[:, 1]
                )
                local.append(vertices[y > y.max() - 0.001].mean(axis=0))
                self.ids.append(g.id)
        self.ids = np.asarray(self.ids)
        self.local = np.array(local)
        self.eyes = np.array([b.m.camera(n).id for n in EYES])
        self.wh = b.m.cam_resolution[self.eyes]
        self.f = self.wh[:, 1] / (2 * np.tan(np.deg2rad(b.m.cam_fovy[self.eyes]) / 2))
        self.mask = np.ones(6, np.uint8)
        self.mask[3] = 0  # Hidden collision proxies must not occlude a visual ray.

    def points(self, b):
        rotation = b.d.geom_xmat[self.ids].reshape(-1, 3, 3)
        return b.d.geom_xpos[self.ids] + np.einsum("kij,kj->ki", rotation, self.local)

    def measure(self, b):
        """Return pixels and the first visible geom per eye and tip. -2 is clipped."""
        pts = self.points(b)
        eyes = b.d.cam_xpos[self.eyes]
        rays = pts[None, :, :] - eyes[:, None, :]
        local = rays @ b.d.cam_xmat[self.eyes].reshape(2, 3, 3)
        depth = -local[:, :, 2]
        near, far = b.m.cam_user[self.eyes].T
        uv = (self.wh[:, None, :] - 1) / 2 + (
            self.f[:, None, None] * local[:, :, :2] * [1, -1]
        ) / np.maximum(depth[:, :, None], 1e-12)
        inside = (
            (depth >= near[:, None])
            & (depth <= far[:, None])
            & np.all((uv >= -0.5) & (uv < self.wh[:, None, :] - 0.5), axis=2)
        )
        first = np.full((2, 4), -2, dtype=np.int32)
        for i, j in zip(*np.nonzero(inside)):
            origin = eyes[i] + rays[i, j] * (near[i] / depth[i, j])
            mj.mj_ray(
                b.m, b.d, origin, rays[i, j], self.mask, True, -1, first[i, j : j + 1]
            )
        return uv, first

    def counts(self, b):
        _, first = self.measure(b)
        return np.all(first == self.ids, axis=0).reshape(2, 2).sum(axis=1)
