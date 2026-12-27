import hashlib
import itertools
from pathlib import Path

import mujoco as mj
import numpy as np
import yaml

from .build import OUT, generate
from .mounts import REFERENCE, layout
from .sources import PORTABLE, ROOT, START, B, asset, sha
from .sources import baseline as baseline


def raw(q):
    j = q.copy()
    j[..., 9] = q[..., 9] + q[..., 10] / 2
    j[..., 10] = -q[..., 9] + q[..., 10] / 2
    return j


def logical(j):
    q = j.copy()
    q[..., 9] = (j[..., 9] - j[..., 10]) / 2
    q[..., 10] = j[..., 9] + j[..., 10]
    return q


def init():
    if PORTABLE:
        from .portable import arrays

        return arrays("reset_q")[0]
    # Redundancy adjustment for forearm clearance at unchanged TCP/ports.
    return np.array(
        [
            [
                0.00854478408102799,
                -0.0005685193702706925,
                -0.0029023886153951572,
                0.0022527044638898097,
                0.012933612481204726,
                -0.006541629717416342,
                -0.0007527665424453961,
                -0.00791079947034401,
                2.4869134529481585e-12,
                9.472977957614148e-13,
                0.0,
            ],
            [
                -0.1029272183996397,
                0.0006546875278865549,
                0.06573101167093043,
                0.01508632573818458,
                -0.18307872659453617,
                0.1089771467210019,
                -0.02671576042206813,
                0.10951885382263615,
                1.2480178002149955e-10,
                9.894562946755059e-11,
                0.0,
            ],
        ]
    ) + logical(
        np.loadtxt(asset(START), delimiter=",", encoding="utf-8")[0].reshape(2, 11)
    )


class Backend:
    def load_model(self, path):
        return mj.MjModel.from_xml_path(str(path))

    def __init__(self, config="configs/bench.yaml"):
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        self.specs = cfg["arms"]
        self.cfg = cfg["provisional"]
        self.mounting = self.cfg["mounting"]
        self.arm_specs, self.sites = layout(self.mounting)
        self.limits = np.array(
            [a["scene_jaw_joint_limits_min_max_speed"] for a in self.arm_specs.values()]
        )
        if PORTABLE:
            from .portable import model_path

            path = model_path(cfg)
        else:
            key = hashlib.sha256(
                (
                    str(cfg)
                    + sha(ROOT / "simulation/build.py")
                    + sha(ROOT / "simulation/mounts.py")
                    + sha(ROOT / "simulation/scene_geometry.py")
                    + sha(B / "SHA256SUMS")
                ).encode()
            ).hexdigest()
            out = OUT if self.mounting == REFERENCE else OUT / self.mounting
            stamp = out / "version"
            if not stamp.exists() or stamp.read_text(encoding="utf-8") != key:
                generate(cfg, out)
                stamp.write_text(key, encoding="utf-8", newline="\n")
            path = out / "bench.xml"
        self.m = m = self.load_model(path)
        self.d = mj.MjData(m)
        self.index = np.array(
            [
                [
                    m.joint(s + j).qposadr[0]
                    for j in [*map(str, range(1, 11)), "jaw1", "jaw2"]
                ]
                for s in "LR"
            ]
        )
        self.disks = np.array(
            [
                [m.joint(s + "disk" + str(j)).qposadr[0] for j in range(1, 5)]
                for s in "LR"
            ]
        )
        # Keep arm proxies first so each arm/environment pair is tested once.
        arms = [
            i for i in np.flatnonzero(m.geom_group == 3) if m.geom(i).name[0] in "LR"
        ]
        fixed = [
            i
            for i in range(m.ngeom)
            if m.geom(i).name.startswith(("scope_", "stand_", "bench"))
        ]

        def test(i, j):
            a, b = m.geom(i).name, m.geom(j).name
            k = lambda n: int(n[2:4]) if n[2:4] == "10" else int(n[2])
            if a[0] not in "LR":
                return False
            if b.startswith("scope"):
                return True
            if b == "bench" or b.startswith("stand_"):
                return k(a) > 0
            if a[0] != b[0]:
                return True
            if {a[1:], b[1:]} == {"p6guide", "p7shell"}:
                return True
            return abs(k(a) - k(b)) > 1 and {k(a), k(b)} != {6, 8}

        self.pairs = np.array(
            [
                (i, j)
                for i, j in itertools.chain(
                    itertools.combinations(arms, 2), itertools.product(arms, fixed)
                )
                if test(i, j)
            ]
        )
        self.ii, self.jj = self.pairs.T
        self.proxies, inv = np.unique(self.pairs.ravel(), return_inverse=True)
        self.proxy_pairs = inv.reshape(-1, 2)
        self.aabb = m.geom_aabb[self.proxies]
        self.r = m.geom_rbound[self.ii] + m.geom_rbound[self.jj]
        self.reset()

    def reset(self):
        mj.mj_resetData(self.m, self.d)
        if self.mounting == REFERENCE:
            self.set(init())
        else:
            from .pad_plan import ready
            from .wound import rows

            q, _ = ready(rows()[0], 1, self.mounting)
            q[:, 10] = 0.24
            self.set(q)
            if not self.valid(q) or self.distance()[0] < self.cfg["margin_m"]:
                raise ValueError("Unsafe installation reset")

    def set(self, q):
        if q.shape != (2, 11) or not np.isfinite(q).all():
            raise ValueError("invalid state")
        self.d.qpos[self.index] = np.column_stack(
            (q[:, :10], q[:, 10] / 2, -q[:, 10] / 2)
        )
        mj.mj_forward(self.m, self.d)

    def observe(self):
        x = self.d.qpos[self.index]
        return np.column_stack((x[:, :10], x[:, 10] - x[:, 11]))

    def distances(self, cut=0.03):
        m, d = self.m, self.d
        diff = d.geom_xpos[self.ii] - d.geom_xpos[self.jj]
        near = np.flatnonzero(np.einsum("ij,ij->i", diff, diff) < (cut + self.r) ** 2)
        # A second conservative broad phase for long instruments and the table.
        # Each transformed local AABB contains the complete collision geometry.
        rotation = d.geom_xmat[self.proxies].reshape(-1, 3, 3)
        center = d.geom_xpos[self.proxies] + np.einsum(
            "nij,nj->ni", rotation, self.aabb[:, :3]
        )
        extent = np.einsum("nij,nj->ni", abs(rotation), self.aabb[:, 3:])
        i, j = self.proxy_pairs[near].T
        sep = abs(center[i] - center[j]) - extent[i] - extent[j]
        near = near[(sep <= cut + 1e-10).all(axis=1)]
        out = []
        for i, j in self.pairs[near]:
            ft = np.empty(6)
            v = mj.mj_geomDistance(m, d, i, j, cut, ft)
            if v < cut:
                out.append((v, int(i), int(j), ft))
        return sorted(out, key=lambda row: row[0])

    def distance(self, cut=0.03):
        hits = self.distances(cut)
        if not hits:
            return cut, "clear"
        v, i, j, _ = hits[0]
        return v, self.m.geom(i).name + "/" + self.m.geom(j).name

    def valid(self, q):
        j = raw(q)
        return (
            np.isfinite(q).all()
            and np.all(j >= self.limits[:, :, 0] - 1e-10)
            and np.all(j <= self.limits[:, :, 1] + 1e-10)
            and np.all((q[:, 10] >= 0) & (q[:, 10] <= self.cfg["grip_max"]))
        )

    def check_increment(self, q, dq):
        """Joint-only constraint, before checking the installed geometry."""
        end = q + dq * self.m.opt.timestep
        if not self.valid(end) or np.any(abs(raw(dq)) > self.limits[:, :, 2] + 1e-9):
            return "limit"
        return ""

    def step(self, dq):
        dt = self.m.opt.timestep
        rejected = self.check_increment(self.observe(), dq)
        if rejected:
            return rejected
        self.d.qvel[self.index] = np.column_stack(
            (dq[:, :10], dq[:, 10] / 2, -dq[:, 10] / 2)
        )
        original = self.d.qpos.copy()
        # Bound relative point travel between tests using conservative radii
        # (m per rad). Each pair can move by twice the fastest arm displacement.
        speed = np.max(abs(dq) @ np.array([2.4] * 6 + [1.0, 0.1, 0.06, 0.04, 0.02]))
        clearance = self.cfg["margin_m"] + speed * dt * 0.5
        if speed == 0:
            v, pair = self.distance(clearance)
            if v < clearance:
                return pair
            self.d.time += dt
            return ""
        for _ in range(2):
            mj.mj_integratePos(self.m, self.d.qpos, self.d.qvel, dt / 2)
            mj.mj_forward(self.m, self.d)
            v, pair = self.distance(clearance)
            if v < clearance:
                self.d.qvel[:] = 0
                np.copyto(self.d.qpos, original)
                mj.mj_forward(self.m, self.d)
                return pair
        self.d.time += dt
        return ""

    def close(self):
        pass
