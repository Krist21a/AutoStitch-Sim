"""Preparation uses the same controller, timestep and limits as manual teleoperation."""

import numpy as np
import pytest

from evaluation.scope import project
from simulation.backend import Backend, init
from simulation.sources import CAM, asset
from simulation.visibility import JawVisibility
from teleoperation.debug import Teleop


@pytest.fixture(scope="module")
def bench():
    return Backend()


def test_tip_visibility(bench):
    b = bench
    b.reset()
    view = JawVisibility(b)
    uv, hits = view.measure(b)
    rows = np.loadtxt(asset(CAM), delimiter=",")
    for i, row in enumerate(rows):
        np.testing.assert_allclose(uv[i], project(row, view.points(b)), atol=1e-6)
    assert (hits[1, 2:] == -2).all()  # Right tool outside right eye at reset.
    assert hits[0, 1] == view.ids[0]  # A leaf hides its partner.
    np.testing.assert_array_equal(view.counts(b), [1, 0])


def test_framing_and_release(bench):
    b = bench
    b.reset()
    t = Teleop(b)
    v = JawVisibility(b)
    q = b.observe()
    for step in range(1300):
        assert not t.update({ord("F")}, 0, 2)
        new = b.observe()
        assert b.valid(new)
        assert np.all(abs(new - q) <= b.limits[:, :, 2] * t.c.dt + 1e-9)
        q = new
        if t.ready:
            break
    assert t.ready and not t.c.prev.any()
    np.testing.assert_array_equal(v.counts(b), [2, 2])
    np.testing.assert_allclose(q[:, 10], init()[:, 10], atol=1e-9)
    for keys in [{ord("F")}, set(), set()]:
        assert not t.update(keys, 0, 2)
        np.testing.assert_array_equal(q, b.observe())
    b.reset()
    t.reset()
    np.testing.assert_array_equal(b.observe(), init())


def test_framing_conflict_and_takeover(bench):
    b = bench
    b.reset()
    t = Teleop(b)
    for _ in range(75):
        assert not t.update({ord("F")}, 1, 2)
    assert t.update({ord("F"), ord("D")}, 1, 2) and t.blocked
    for _ in range(80):
        assert t.update({ord("D")}, 1, 2)
    assert not t.c.prev.any()
    q = b.observe()
    assert not t.update(set(), 1, 2)
    np.testing.assert_array_equal(b.observe(), q)
    for _ in range(30):
        assert not t.update({ord("F")}, 1, 2)
    t.stop()
    for _ in range(90):
        assert not t.update(set(), 0, 1)
    assert not t.c.prev.any()
    held = b.observe()[1]
    for _ in range(25):
        assert not t.update({ord("A")}, 0, 1)
    np.testing.assert_allclose(held, b.observe()[1], atol=1e-8)
