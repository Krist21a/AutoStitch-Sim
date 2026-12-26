from simulation.backend import Backend, init
from teleoperation.debug import Teleop
import numpy as np


def test_brake_reverse_and_takeover():
    b = Backend()
    controller = Teleop(b)
    for keys, hand in [({68}, 0), ({73, 68}, 2), ({65}, 1), ({71}, 0), ({340, 87}, 0)]:
        for tick in range(80):
            if tick == 35:
                controller.stop()
            before = b.observe()
            assert not controller.update(keys if tick < 35 else set(), hand, 1)
            if tick >= 75:
                np.testing.assert_array_equal(before, b.observe())
        assert not controller.c.prev.any()
    b.reset()
    controller.reset()
    np.testing.assert_array_equal(init(), b.observe())
