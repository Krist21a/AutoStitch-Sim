import csv
import itertools
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from simulation.backend import Backend, init, logical, raw
from simulation.sources import PORTABLE, ROOT, B


@pytest.fixture(scope="module")
def b():
    return Backend()


def bbox(b, s, name):
    m, d = b.m, b.d
    ref = d.body(s + "6")
    g = d.geom(s + name)
    idx = m.geom(s + name).dataid[0]
    j = m.mesh_vertadr[idx]
    points = m.mesh_vert[j : j + m.mesh_vertnum[idx]] @ g.xmat.reshape(3, 3).T + g.xpos
    v = (points - ref.xpos) @ ref.xmat.reshape(3, 3)
    return np.r_[v.min(0), v.max(0)]


@pytest.mark.skipif(
    PORTABLE, reason="Independent comparison requires the original source bundle"
)
def test_cad(b):
    with (B / "reports/assembly_crosscheck.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 49
    for s in "LR":
        q = init()
        for x in [0, 0.1, 0.2]:
            q[:, 6] = x
            b.set(q)
            for r in rows:
                expected = np.fromstring(r["connection_bbox_m"], sep=" ")
                if r["insertion_group"] == "carriage":
                    expected[[1, 4]] += x
                actual = bbox(b, s, Path(r["alias"]).stem)
                assert np.max(abs(expected - actual)) < 3e-6, (
                    r["alias"],
                    actual,
                    expected,
                )
        for n in range(4):
            b.reset()
            state = b.observe()
            b.d.qpos[b.disks["LR".index(s), n]] = 1.0
            mj.mj_forward(b.m, b.d)
            assert np.array_equal(state, b.observe())
            assert abs(b.d.qpos[b.disks["LR".index(s), n]] - 1) < 1e-12


def test_sweep(b):
    b.reset()
    assert b.distance()[0] >= 0.001
    assert np.allclose(logical(raw(init())), init())
    out = ROOT / "runs/s1" / f"sweep-{time.time_ns()}.jsonl"
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w") as f:
        for k, s in enumerate("LR"):
            b.reset()
            fixed = b.d.site("RL"[k] + "tcp").xpos.copy()
            nominal = b.d.site(s + "tcp").xpos.copy()
            for j in range(11):
                q = init()
                lo, hi = b.limits[k, j, :2]
                if j == 9:
                    lo, hi = lo + q[k, 10] / 2, hi - q[k, 10] / 2
                if j == 10:
                    lo, hi = 0, 0.6
                for u in np.r_[
                    0.001,
                    0.25,
                    0.5,
                    0.75,
                    0.999,
                    np.linspace(0.999, 0.001, 101),
                    np.linspace(0.001, 0.999, 101),
                ]:
                    q[k, j] = lo + u * (hi - lo)
                    b.set(q)
                    assert b.valid(q) and np.allclose(b.observe(), q)
                    assert np.allclose(b.d.site("RL"[k] + "tcp").xpos, fixed)
                    t = b.d.site(s + "tcp").xpos
                    if j == 10:
                        assert np.allclose(t, nominal)
                        assert np.allclose(
                            b.d.qpos[b.index[k, -2:]], [q[k, 10] / 2, -q[k, 10] / 2]
                        )
                    print(
                        json.dumps([s, j, u, q.tolist(), t.tolist(), *b.distance()]),
                        file=f,
                    )
            for a, r, p, y in itertools.product(
                [0, 0.1, 0.2], [-4.36, 0, 4.36], [-1.57, 0, 1.57], [-1.0, 0, 1.0]
            ):
                q = init()
                q[k, 6:] = [a, r, p, y, 0]
                b.set(q)
                print(
                    json.dumps(
                        [
                            s,
                            "extreme",
                            a,
                            q.tolist(),
                            b.d.site(s + "tcp").xpos.tolist(),
                            *b.distance(),
                        ]
                    ),
                    file=f,
                )


def test_instrument_mount(b):
    """Recover the OBJ frame after MuJoCo principal-axis recentering."""
    for insertion in (0.0, 0.05, 0.10, 0.15):
        for roll in (0.0, 1.4, -1.4):
            q = init()
            q[:, 6:8] = [insertion, roll]
            b.set(q)
            for side in "LR":
                housing = b.d.geom(side + "housing_Si")
                mesh = b.m.geom(side + "housing_Si").dataid[0]
                correction = np.empty(9)
                mj.mju_quat2Mat(correction, b.m.mesh_quat[mesh])
                basis = housing.xmat.reshape(3, 3) @ correction.reshape(3, 3).T
                origin = housing.xpos - basis @ b.m.mesh_pos[mesh]
                disks = np.array(
                    [b.d.body(side + "disk" + str(j)).xpos for j in range(1, 5)]
                )
                sockets = (disks - origin) @ basis
                # Disc array centred on the case, inputs facing the carriage.
                np.testing.assert_allclose(
                    sockets[:, [0, 2]].mean(0), [0, 0], atol=3e-6
                )
                np.testing.assert_allclose(sockets[:, 1], -0.01730, atol=3e-6)
                p0, p1 = (b.d.site(side + n).xpos for n in ("rod0", "rod1"))
                np.testing.assert_allclose(basis[:, 0], (p1 - p0) / 0.45213, atol=1e-8)
                np.testing.assert_allclose((origin - p0) @ basis[:, 1:], 0, atol=1e-8)
                # Measure the actual visible shaft, not the RCM sites alone.
                roll_mesh = b.m.geom(side + "roll_4670").dataid[0]
                first = b.m.mesh_vertadr[roll_mesh]
                verts = b.m.mesh_vert[first : first + b.m.mesh_vertnum[roll_mesh]]
                shaft = b.d.geom(side + "roll_4670")
                v = (verts @ shaft.xmat.reshape(3, 3).T + shaft.xpos - origin) @ basis
                assert 0.03059 < v[:, 0].min() < 0.03061
                assert v[:, 0].max() > 0.42
                np.testing.assert_allclose(
                    (v.max(0) + v.min(0))[1:] / 2, 0, atol=0.00001
                )
    b.reset()


def test_bench_before_guide(b):
    for k, pair in enumerate(("Lp10jaw2/bench", "Rp10jaw1/bench")):
        # Original guide fixture at 160 mm now intersects the actual tabletop.
        q = init()
        q[k, 6] = 0.160
        b.set(q)
        distance, hit = b.distance()
        assert distance < 0 and hit == pair
        assert b.step(np.zeros_like(q)) == pair

        b.reset()
        velocity = np.zeros_like(q)
        velocity[k, 6] = 0.05
        for _ in range(2001):
            old = b.observe()
            reason = b.step(velocity)
            if reason:
                break
        assert reason == pair and old[k, 6] < 0.160
        np.testing.assert_array_equal(b.observe(), old)
        assert b.distance()[0] >= b.cfg["margin_m"]
        assert b.step(-velocity) == ""
        assert b.observe()[k, 6] < old[k, 6]
    b.reset()


def test_guide_stop_and_reverse(b):
    for k, side in enumerate("LR"):
        # S1 isolated guide fixture. Elevate the arm above the work surface.
        q = init()
        q[k, 1] += (0.1, -0.1)[k]
        q[k, 6] = 0.160
        b.set(q)
        assert b.valid(q) and b.distance()[0] >= b.cfg["margin_m"]
        velocity = np.zeros_like(q)
        velocity[k, 6] = 0.05
        for _ in range(30):
            old = b.observe()
            reason = b.step(velocity)
            if reason:
                break
        assert reason == f"{side}p6guide/{side}p7shell"
        np.testing.assert_array_equal(b.observe(), old)
        assert b.distance()[0] >= b.cfg["margin_m"]
        assert b.step(-velocity) == ""
        assert b.observe()[k, 6] < old[k, 6]
    b.reset()
