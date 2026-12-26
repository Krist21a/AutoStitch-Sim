"""Deterministic geometry fixtures, separate from the free-body experiment."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluation.suture_audit import nominal
from perception.stereo import centroids
from simulation.pad_plan import END, EXCHANGE, START, needle_at
from simulation.suture import PadBench
from simulation.wound import Wound, height, line_nodes, rows
from teleoperation.suture import RunningSuture


def sample(o, theta):
    t = needle_at(o, theta)
    return np.r_[t[:3, 3], np.roll(Rotation.from_matrix(t[:3, :3]).as_quat(), 1)]


def test_actual_incision_and_circle():
    targets = rows()
    assert len(targets) == 3 and np.allclose(np.diff(targets[:, 1]), 0.007)
    for o in targets:
        expected = nominal(o)
        assert np.all(np.diff(expected[:, 0]) < 0)
        assert expected[1, 0] > o[0] > expected[2, 0]
        assert np.min(expected[[0, -1], 2]) - height(o[:2]) > 0.003
    with pytest.raises(ValueError):
        height([0, 0])


def test_tail_path_preserved_on_next_row():
    pad = Wound()
    for i, o in enumerate(rows(), 1):
        for theta in np.linspace(START, END, 350):
            pad.step(sample(o, theta), 0.01)
        assert not pad.fault
        assert len(pad.tip) == len(pad.tail) == i * 4
        assert len(pad.paths) == i
        assert np.allclose(pad.tip[-4:], nominal(o), atol=0.00003)
        line = line_nodes(pad, np.array([0.018, -0.54, 0.611]), 0.00014)
        assert len(line) < 257
        for p in pad.tail:
            assert np.linalg.norm(line - p, axis=1).min() < 1.0e-8


def test_tail_cannot_miss_previous_entry():
    o = rows()[0]
    pad = Wound()
    for theta in np.linspace(START, END, 360):
        pad.step(sample(o + [0, 0.002 if theta > EXCHANGE else 0, 0], theta), 0.01)
    assert pad.fault == "Tail missed channel"


def test_partial_sphere_in_rgb():
    x, y = np.meshgrid(np.arange(100), np.arange(80))
    image = np.zeros((80, 100, 3), np.uint8)
    image[((x - 47) ** 2 + (y - 39) ** 2 <= 64) & (x <= 51)] = [255, 0, 0]
    raw = centroids(image)[0]
    fit = centroids(image, fit_disk=True)
    assert np.linalg.norm(fit[0] - [47, 39]) < np.linalg.norm(raw - [47, 39])
    assert np.isnan(fit[1:]).all()


def test_preload_visual_stop_and_reset():
    b = PadBench()
    ctrl = RunningSuture(b)
    assert b.contacts.tolist() == [False, True]
    assert not b.needle.rest and b.distance()[0] > 0.001
    assert len(ctrl.shots) == 6
    assert [ctrl.arcs[i][0] for i in ctrl.arcs] == [1, 0, 0, 1] * 3
    for _ in range(10):
        ctrl.update({70}, 0, 2)
    assert ctrl.pending
    from perception.frame import capture

    blank = np.zeros((960, 1080, 3), np.uint8)
    ctrl.receive(capture(ctrl, [blank, blank]))
    assert ctrl.fault.startswith("Optical stop") and not b.pad.tip
    b.reset()
    ctrl.reset()
    assert not ctrl.fault and not ctrl.observations and ctrl.completed == 0
    assert not b.pad.paths and ctrl.phase == "1 Aim R"


def test_interlock_vetoes_empty_motion():
    ctrl = RunningSuture(PadBench())
    ctrl.index = ctrl.actions.index("Drive R")
    ctrl.complete_goal(ctrl.plan[ctrl.index])
    assert ctrl.fault == "Incomplete pad traversal" and ctrl.completed == 0


def test_guide_braking_and_donor_preload():
    b = PadBench()
    nominal = b.limits.copy()
    ctrl = RunningSuture(b)
    # Exercise the local controller guard without modifying either bare
    # slide's catalogue limits or the previous S2 controller.
    assert np.all(ctrl.c.limit[6::11, 1] == 0.154)
    assert not np.shares_memory(ctrl.c.limit, b.limits)
    assert np.array_equal(nominal, b.limits)
    ctrl.index = ctrl.actions.index("Align R")
    approach = ctrl.plan[ctrl.index]
    q = b.observe()
    q[:, 10] = approach.grip
    before = approach.grip[0]
    b.needle.load[:] = [0.035, 0.037, 0.0, 0.0]
    cmd, ok = ctrl.guided_command(approach.pose, q, 2)
    assert not ok and cmd[0, 6] < 0
    assert ctrl.plan[ctrl.index + 2].grip[0] == before - 0.00025
    assert ctrl.plan[ctrl.index + 3].grip[0] > before
    b.needle.load[:2] = [0.09, 0.095]
    q[:, 10] = approach.grip
    cmd, _ = ctrl.guided_command(approach.pose, q, 2)
    assert cmd[0, 6] == 0
