"""World-frame analytical chain. No simulator or graphics dependencies."""

import numpy as np
from scipy.spatial.transform import Rotation


def log(R):
    return Rotation.from_matrix(R).as_rotvec()


def exp(w):
    return Rotation.from_rotvec(w).as_matrix()


def error(goal, t):
    return np.r_[goal[:3, 3] - t[:3, 3], log(goal[:3, :3] @ t[:3, :3].T)]


def damp(A, b):
    U, s, V = np.linalg.svd(A, full_matrices=False)
    lam = 0.00001 + 0.002 * max(0.0, 1 - s[-1] / 0.004) ** 2
    return V.T @ ((s / (s * s + lam * lam)) * (U.T @ b)), s[-1], lam


class Chain:
    def __init__(self, spec):
        self.A = np.asarray(spec["scene_fixed_links"]).reshape(-1, 4, 4)[:10]
        self.port = np.asarray(spec["scene_port_m"])
        self.limits = np.array(spec["scene_jaw_joint_limits_min_max_speed"])
        self.tool = np.array(
            [[0, -1, 0, 0], [0, 0, 1, 0.0102], [-1, 0, 0, 0], [0, 0, 0, 1.0]]
        )

    def state(self, q):
        if q.shape != (11,) or not np.isfinite(q).all():
            raise ValueError("state")
        axes = np.empty((10, 3))
        points = np.empty_like(axes)
        c, s = np.cos(q), np.sin(q)
        t = np.eye(4)
        for i, f in enumerate(self.A):
            t = t @ f
            axes[i] = t[:3, 2]
            points[i] = t[:3, 3]
            if i == 6:
                t[:3, 3] += q[i] * axes[i]
            else:
                t[:3, :2] = t[:3, :2] @ np.array([[c[i], -s[i]], [s[i], c[i]]])
        tcp = t @ self.tool
        axes[6] = 0
        J = np.zeros((6, 11))
        J[:3, :10] = np.cross(axes, tcp[:3, 3] - points).T
        J[3:, :10] = axes.T
        J[:3, 6] = axes[7]
        a, u = points[7], axes[7]
        v = self.port - a
        length = v @ u
        e = a + length * u - self.port
        du = np.cross(axes[:7], u).T
        da = np.cross(axes[:7], a - points[:7]).T
        da[:, 6] = u
        D = np.zeros((3, 11))
        D[:, :7] = (np.eye(3) - np.outer(u, u)) @ da + (
            length * np.eye(3) + np.outer(u, v)
        ) @ du
        return tcp, J, e, D, length, u

    def linear(self, q):
        t, J, e, D, l, u = self.state(q)
        if not 0 < l < 0.45213:
            raise ValueError("segment")
        a = np.eye(3)[np.argmin(abs(u))]
        v = np.cross(a, u)
        v /= np.linalg.norm(v)
        P = np.stack([v, np.cross(u, v)])
        return t, J, P @ e, P @ D

    def within(self, q):
        a = q.copy()
        a[9:] = [q[9] + q[10] / 2, -q[9] + q[10] / 2]
        return 0 <= q[10] <= 0.6 and np.all(
            (a >= self.limits[:, 0]) & (a <= self.limits[:, 1])
        )

    def ik(self, q, target):
        if (
            target.shape != (4, 4)
            or not np.isfinite(target).all()
            or not np.allclose(target[3], [0, 0, 0, 1])
        ):
            raise ValueError("input")
        R = target[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-7) or np.linalg.det(R) < 0:
            raise ValueError("rotation")
        if np.linalg.norm(target[:3, 3] - self.A[0, :3, 3]) > 2:
            raise ValueError("unreachable")
        q = q.copy()
        scale = np.array([1, 1, 1, 0.1, 0.1, 0.1, 2, 2])

        def system(q):
            t, J, e, D = self.linear(q)
            return np.vstack([J, D]) * scale[:, None], np.r_[
                error(target, t), -e
            ] * scale

        for _ in range(80):
            A, z = system(q)
            if np.linalg.norm(z) < 1e-8 and self.within(q):
                return q
            dx, *_ = damp(A, z)
            dx /= max(1, np.max(abs(dx)) / 0.14, abs(dx[6]) / 0.01)
            for i in range(12):
                p = q + dx * (0.5**i)
                if not self.within(p):
                    continue
                try:
                    val = system(p)[1]
                except ValueError:
                    continue
                if val @ val < z @ z:
                    q = p
                    break
            else:
                break
        raise ValueError("IK infeasible")
