"""Stereo marker tracking from RGB images only. Inputs use pixel-centre coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


class TrackingLost(ValueError):
    pass


@dataclass
class Observation:
    pose: np.ndarray
    xyz: np.ndarray
    uv: np.ndarray
    used: np.ndarray
    rms: float


def centroids(rgb, *, fit_disk=False):
    r, g, b = rgb.transpose(2, 0, 1)
    masks = [
        (r > 200) & (g < 70) & (b < 139),
        (r < 117) & (g > 200) & (b < 110),
        (r < 115) & (g < 159) & (b > 200),
        (r > 200) & (g > 180) & (b < 79),
        (r > 200) & (g < 72) & (b > 184),
    ]
    out = np.full((5, 2), np.nan)
    for j, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        if 18 <= len(x) <= 600 and max(np.ptp(x), np.ptp(y)) <= 32:
            if not fit_disk:
                out[j] = [x.mean(), y.mean()]
                continue
            # The arc hides the centre of some spheres. Fit the outer
            # silhouette rather than the centre of the remaining crescent.
            pts = np.column_stack((x, y))
            if (
                min(np.ptp(x), np.ptp(y)) < 3
                or np.linalg.matrix_rank(pts - pts.mean(0)) < 2
            ):
                continue
            hull = pts[ConvexHull(pts).vertices]
            A = np.column_stack((2 * hull, np.ones(len(hull))))
            circle = np.linalg.lstsq(A, np.sum(hull**2, axis=1), rcond=None)[0]
            center = circle[:2]
            radii = np.linalg.norm(hull - center, axis=1)
            if 2 < radii.mean() < 15 and np.ptp(radii) < 3:
                out[j] = center
    return out


class Stereo:
    def __init__(self, rows, markers, *, fit_disk=False):
        self.fit_disk = fit_disk
        self.model = np.asarray(markers)
        projections = []
        self.wh = rows[:, :2]
        for row in rows:
            w, h, fov = row[:3]
            f = max(w, h) / (2 * np.tan(fov * 0.5))
            K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
            t = np.eye(4)
            t[:3] = row[3:].reshape(3, 4)
            projections.append(K @ np.diag([-1, -1, 1]) @ np.linalg.inv(t)[:3])
        self.P = np.stack(projections)

    def triangulate(self, pair):
        a = (pair[:, :, None] * self.P[:, 2:3, :] - self.P[:, :2, :]).reshape(4, 4)
        w = np.linalg.svd(a)[2][-1]
        if abs(w[-1]) < 1e-10:
            raise TrackingLost("parallel rays")
        out = w / w[-1]
        if np.any(self.P[:, 2] @ out < 0.01) or np.any(self.P[:, 2] @ out > 2.0):
            raise TrackingLost("invalid disparity")
        return out[:3]

    def project(self, xyz):
        p = self.P @ np.column_stack([xyz, np.ones(len(xyz))]).T
        return (p[:, :2, :] / p[:, 2:3, :]).transpose(0, 2, 1)

    def solve(self, uv):
        try:
            return self._estimate(uv)
        except TrackingLost:
            indices = np.flatnonzero(np.isfinite(uv).all(axis=(0, 2)))
            if len(indices) < 4:
                raise
            # Refit one missing correspondence when a jaw truncates a marker.
            options = []
            for i in indices:
                reduced = uv.copy()
                reduced[:, i] = np.nan
                try:
                    options.append(self._estimate(reduced))
                except TrackingLost:
                    continue
            if not options:
                raise
            return min(options, key=lambda fit: fit.rms)

    def _estimate(self, uv):
        ids = np.flatnonzero(np.isfinite(uv).all(axis=(0, 2)))
        if len(ids) < 3:
            raise TrackingLost("need three stereo markers")
        xyz = np.stack([self.triangulate(uv[:, i]) for i in ids])
        a = self.model[ids]
        U, _, Vt = np.linalg.svd((xyz - xyz.mean(0)).T @ (a - a.mean(0)))
        R = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
        p = xyz.mean(0) - R @ a.mean(0)

        def predict(x):
            return Rotation.from_rotvec(x[:3]).apply(a) + x[3:]

        def residual(x):
            return (self.project(predict(x)) - uv[:, ids]).ravel()

        fit = least_squares(
            residual,
            np.r_[Rotation.from_matrix(R).as_rotvec(), p],
            loss="soft_l1",
            f_scale=0.65,
            max_nfev=35,
        )
        rms = float(np.sqrt(np.mean(fit.fun**2)))
        if not fit.success or rms > 0.85 or np.max(abs(fit.fun)) > 2.25:
            raise TrackingLost("inconsistent stereo fit")
        W = np.eye(4)
        W[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
        W[:3, 3] = fit.x[3:]
        return Observation(W, self.model @ W[:3, :3].T + W[:3, 3], uv, ids, rms)

    def observe(self, pair):
        if len(pair) != 2 or any(
            tuple(im.shape) != (int(h), int(w), 3) for im, (w, h) in zip(pair, self.wh)
        ):
            raise TrackingLost("sensor resolution")
        return self.solve(
            np.stack([centroids(im, fit_disk=self.fit_disk) for im in pair])
        )
