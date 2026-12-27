"""Installed empty tools must frame the wound without changing fixture or hand."""

from types import SimpleNamespace

import numpy as np

from evaluation.posture import measure
from evaluation.run import actual
from simulation.mounts import INSTALLED, layout
from simulation.upright import UprightBench
from simulation.visibility import JawVisibility
from teleoperation.debug import Teleop
from teleoperation.framing import preparation_poses


def test_installed_unloaded_reset_and_framing():
    original, _ = layout(INSTALLED)
    b = UprightBench()
    home = b.observe()
    report = measure(b)
    assert report["visible"] == [2, 2]
    assert report["gap_mm"] > 4.0
    assert report["L"]["base_mm"][2] == report["R"]["base_mm"][2]
    assert report["L"]["shoulder_axis"][0] > 0.8
    assert report["R"]["shoulder_axis"][0] < -0.8
    for side in "LR":
        assert (
            b.arm_specs[side]["scene_fixed_links"] == original[side]["scene_fixed_links"]
        )
        np.testing.assert_allclose(
            report[side]["port_mm"], np.array(b.arm_specs[side]["scene_port_m"]) * 1000
        )
        _, behind, above = report[side]["elbow_from_base_mm"]
        assert behind > 0 and above > 300
        assert report[side]["rail_toward_pad"] > 0.5
        assert report[side]["rcm_mm"] < 0.1
    assert report["L"]["tcp_mm"][0] > 0 > report["R"]["tcp_mm"][0]

    # The framing target needs only encoder readings and nominal calibration.
    encoders = SimpleNamespace(arm_specs=b.arm_specs, sites=b.sites, observe=b.observe)
    t = Teleop(b)
    np.testing.assert_allclose(preparation_poses(encoders), t.frame_goals)
    for _ in range(1300):
        assert not t.update({ord("F")}, 0, 2)
        assert b.valid(b.observe()) and b.distance()[0] >= b.cfg["margin_m"]
        assert max(actual(b, k)[1] for k in (0, 1)) < 0.0001
        if t.ready:
            break
    assert t.ready and not t.c.prev.any()
    assert not np.allclose(b.observe(), home)
    np.testing.assert_array_equal(JawVisibility(b).counts(b), [2, 2])
    np.testing.assert_allclose(b.observe()[:, 10], home[:, 10], atol=1e-9)
    final = measure(b)
    for side in "LR":
        assert final[side]["port_mm"] == report[side]["port_mm"]
    assert layout(INSTALLED)[0] == original
    b.reset()
    t.reset()
    np.testing.assert_array_equal(b.observe(), home)
