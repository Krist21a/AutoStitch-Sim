import csv
import itertools
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from simulation.backend import Backend, init, logical, raw
from simulation.sources import ROOT, B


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
