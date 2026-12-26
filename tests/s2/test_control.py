import numpy as np
import pytest

from control.servo import Servo
from evaluation.run import actual, ref
from kinematics.chain import exp
from simulation.backend import Backend, init
from teleoperation.debug import Teleop


@pytest.fixture(scope="module")
def b():
    return Backend()


def test_reset(b):
    b.reset()
    for k in range(2):
        pose, r = actual(b, k)
        t, e, l = ref(k, init()[k])
        np.testing.assert_allclose(t, pose, atol=1e-7)
        assert r < 1e-7 and np.linalg.norm(e) < 1e-7 and 0 < l < 0.45213


def test_stop(b):
    for keys, hand in [({68}, 0), ({340, 68}, 1), ({68, 73}, 2), ({71}, 0)]:
        b.reset()
        t = Teleop(b)
        for i in range(90):
            if i == 40:
                t.stop()
            msg = t.update(keys if i < 40 else set(), hand, 1)
            assert not msg, (i, msg)
        assert not t.c.prev.any()
        q = b.observe()
        assert np.max(abs(q - init())) > 1e-6
        if hand != 2:
            np.testing.assert_allclose(q[1 - hand], init()[1 - hand], atol=1e-8)
        t.update(set(), hand, 1)
        np.testing.assert_array_equal(q, b.observe())


def test_rejections(b):
    b.reset()
    c = Servo(b)
    t = np.array([actual(b, k)[0] for k in range(2)])
    old = b.observe()
    t[0, :3, 3] = t[1, :3, 3]
    with pytest.raises(ValueError, match="conflict"):
        c.solve(t, old[:, 10])
    with pytest.raises(ValueError, match="acceleration"):
        c.apply(np.ones((2, 11)))
    np.testing.assert_array_equal(old, b.observe())


def test_turn(b):
    b.reset()
    c = Servo(b)
    for k in range(2):
        t = actual(b, k)[0]
        t[:3, :3] = exp(np.array([0.02, 0, 0])) @ t[:3, :3]
        x = c.chains[k].ik(init()[k], t)
        assert np.max(abs(ref(k, x)[0] - t)) < 1e-6
