import numpy as np
import osqp
from scipy import sparse

from kinematics.chain import Chain, damp, error
from simulation.backend import baseline, mj, raw

from .guards import collision_kind, goal_guard


class Servo:
    def __init__(self, b):
        if any(x["tool_id"] != 420006 for x in b.specs.values()):
            raise ValueError("S2 requires the verified 420006 TCP")
        self.b = b
        self.chains = [Chain(a) for a in baseline()["arms"].values()]
        self.dt = b.cfg["control_dt"]
        self.acc = np.tile(b.cfg["acceleration"], 2)
        self.limit = b.limits.reshape(22, 3)
        self.map = np.eye(22)
        for i in (9, 20):
            self.map[i : i + 2, i : i + 2] = [[1, 0.5], [-1, 0.5]]
        self.prev = np.zeros(22)
        self.diag = {}

    def gradient(self, i, j, ft):
        b = self.b
        row = np.zeros(b.m.nv)
        jac = np.zeros((3, b.m.nv))
        u = ft[3:] - ft[:3]
        u /= max(np.linalg.norm(u), 1e-12)
        for geom, p, sign in [(i, ft[:3], -1), (j, ft[3:], 1)]:
            mj.mj_jac(b.m, b.d, jac, None, p, int(b.m.geom_bodyid[geom]))
            row += sign * u @ jac
        g = row[b.index]
        return np.column_stack((g[:, :10], (g[:, 10] - g[:, 11]) / 2)).ravel()

    def solve(self, goals, grip, active=(True, True), *, framing=False):
        b = self.b
        dt = self.dt
        q = b.observe()
        if not b.valid(q) or not np.isfinite(grip).all():
            raise ValueError("input")
        problem = goal_guard(goals, active, self.chains)
        if problem:
            raise ValueError(problem)
        if (
            np.shape(grip) != (2,)
            or np.any(np.asarray(grip) < 0)
            or np.any(np.asarray(grip) > b.cfg["grip_max"])
        ):
            raise ValueError("grip")
        H = np.eye(22) * 1e-9
        f = np.zeros(22)
        rows = []
        lo = []
        hi = []

        def add(A, l, h):
            rows.extend(A)
            lo.extend(l)
            hi.extend(h)

        def bounds(A, x, lower, upper, v, a):
            def brake(d):
                # The first physics substeps still contain the old velocity.
                # Leave at least two control ticks near a joint stop so a
                # bounded acceleration can brake the interpolated command.
                offset = 1.6 * a * dt
                return 0.8 * (np.sqrt(offset**2 + 2 * a * np.maximum(0, d)) - offset)

            add(
                A,
                np.maximum.reduce([-v, A @ self.prev - a * dt, -brake(x - lower)]),
                np.minimum.reduce([v, A @ self.prev + a * dt, brake(upper - x)]),
            )

        low, high, speed = self.limit.T
        bounds(self.map, self.map @ q.ravel(), low, high, speed, self.acc)
        L, U, V = low.copy(), high.copy(), speed.copy()
        L[10::11] = 0
        U[10::11] = b.cfg["grip_max"]
        bounds(np.eye(22), q.ravel(), L, U, V, self.acc)
        sig = []
        for k, c in enumerate(self.chains):
            sl = slice(k * 11, k * 11 + 11)
            block = np.eye(22)[sl]
            if not active[k]:
                if np.max(abs(self.prev[sl])) < 1e-9:
                    add(block, np.zeros(11), np.zeros(11))
                else:
                    H[sl, sl] += np.eye(11)
                continue
            t, J, e, D = c.linear(q[k])
            g = goals[k]
            if (
                g.shape != (4, 4)
                or not np.isfinite(g).all()
                or not np.allclose(g[:3, :3].T @ g[:3, :3], np.eye(3), atol=1e-7)
                or np.linalg.det(g[:3, :3]) < 0
                or not np.allclose(g[3], [0, 0, 0, 1])
            ):
                raise ValueError("input")
            if np.linalg.norm(g[:3, 3] - c.A[0, :3, 3]) > 2:
                raise ValueError("unreachable")
            scale = np.array([1, 1, 1, 0.1, 0.1, 0.1])
            A = J * scale[:, None]
            y = error(g, t) * scale / dt
            _, sv, lam = damp(np.vstack([A, D]), np.r_[y, -e / dt])
            sig.append(sv)
            # Joint centering is subordinate to TCP and fixed port.
            center = (L[sl] + U[sl]) / 2
            bias = (center - q[k]) * 0.001
            H[sl, sl] += A.T @ A + np.eye(11) * (lam**2 + 2e-6)
            f[sl] -= A.T @ y + lam**2 * bias + self.prev[sl] * 2e-6
            H[sl.stop - 1, sl.stop - 1] += 0.01
            f[sl.stop - 1] -= 0.01 * (grip[k] - q[k, 10]) / dt
            add(D @ block, -e / dt, -e / dt)
        nearest = b.distances(0.012)
        for v, i, j, ft in nearest:
            if v < b.cfg["margin_m"]:
                raise ValueError(
                    collision_kind(b.m.geom(i).name + "/" + b.m.geom(j).name)
                )
            grad = self.gradient(i, j, ft)
            reserve = min(0.0015, max(0.0, v - b.cfg["margin_m"]) * 0.85)
            if framing:
                # Use redundant motion early to protect another 3 mm when available.
                reserve = max(reserve, min(v - b.cfg["margin_m"], 0.003))
            add([grad], [-(v - b.cfg["margin_m"] - reserve) * 7], [np.inf])
        # Solve the equality QP first. Add violated inequality rows one at a time.
        A = np.asarray(rows)
        low, high = np.asarray(lo), np.asarray(hi)
        eq = low == high
        E = A[eq]
        y = low[eq]
        G = np.concatenate([A[~eq], -A[~eq]])
        h = np.r_[high[~eq], -low[~eq]]
        working = []
        for _ in range(15):
            C = np.vstack([E, G[working]])
            M = np.block([[H, C.T], [C, np.zeros((len(C), len(C)))]])
            try:
                sol = np.linalg.solve(M, np.r_[-f, y, h[working]])
            except np.linalg.LinAlgError:
                break
            v = sol[:22]
            slack = G @ v - h
            if slack.max() > 1e-10:
                j = int(slack.argmax())
                if j in working:
                    break
                working.append(j)
            elif working and np.min(sol[22 + len(E) :]) < -1e-10:
                working.pop(int(np.argmin(sol[22 + len(E) :])))
            elif np.all(np.isfinite(v)) and np.max(abs(E @ v - y), initial=0) < 1e-9:
                self.diag = dict(
                    sigma=min(sig, default=0),
                    status="active-set",
                    distance=b.distance(),
                )
                return v.reshape(2, 11)
            else:
                break
        solver = osqp.OSQP()
        if np.any(np.array(lo) > np.array(hi) + 1e-10):
            raise ValueError("braking")
        solver.setup(
            P=sparse.csc_matrix(H * 1e4),
            q=f * 1e4,
            A=sparse.csc_matrix(np.asarray(rows)),
            l=np.array(lo),
            u=np.array(hi),
            verbose=False,
            eps_abs=2e-8,
            eps_rel=2e-8,
            max_iter=3000,
            polishing=True,
            rho=0.001,
        )
        res = solver.solve(raise_error=False)
        self.diag = dict(
            sigma=min(sig, default=0), status=res.info.status, distance=b.distance()
        )
        if res.info.status_val != 1:
            raise ValueError(res.info.status)
        return res.x.reshape(2, 11)

    def apply(self, v, callback=None):
        b = self.b
        if not np.isfinite(v).all():
            raise ValueError("nonfinite")
        delta = v - self.prev.reshape(2, 11)
        if np.any(
            np.maximum(abs(raw(delta)), abs(delta)).ravel() > self.acc * self.dt + 1e-9
        ):
            raise ValueError("acceleration")
        steps = round(self.dt / b.m.opt.timestep)
        for i in range(1, steps + 1):
            # Linear velocity ramp enforces the acceleration bound at each physics step.
            reason = b.step(v - delta * (1 - i / steps))
            if reason:
                raise ValueError(reason)
            for k, s in enumerate("LR"):
                a = b.d.site(s + "rod0").xpos
                u = b.d.site(s + "rod1").xpos - a
                d = self.chains[k].port - a
                r = d @ u / (u @ u)
                if not 0 < r < 1 or np.linalg.norm(d - r * u) > 0.0001:
                    raise ValueError("RCM")
            if callback:
                callback()
        self.prev = v.ravel().copy()
