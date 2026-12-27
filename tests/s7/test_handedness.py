"""Both operator displays keep the UR5e on the right, without changing sensor data."""

import numpy as np
import mujoco as mj
from simulation.sources import baseline, CAM, asset
from simulation.views import (
    operator_scope,
    operator_pixels,
    camera,
    optics,
    options,
    side_by_side,
    VIEWS,
)
from simulation.scene_geometry import EYES
from simulation.suture import PadBench
from simulation.visibility import JawVisibility
from evaluation.scope import project


def test_operator_eye_roll_preserves_sensors_and_bindings():
    b = PadBench()
    scene = mj.MjvScene(b.m, maxgeom=3000)
    cam = camera(b, VIEWS["stereo"])
    mats = b.d.cam_xmat.copy()
    q = b.observe()
    mj.mjv_updateScene(b.m, b.d, options(), None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
    optics(b.m, cam, scene)
    side_by_side(b, scene)
    operator_scope(scene)
    xyz = JawVisibility(b).points(b).reshape(2, 2, 3).mean(axis=1)
    for k, (side, hand, model) in enumerate(
        (("L", "left", "ur5"), ("R", "right", "ur5e"))
    ):
        spec = b.specs[side]
        assert spec["model"] == baseline()["arms"][side]["model"] == model
        assert (
            spec["operator_hand"] == hand
            and spec["scene_id"] == side + "_" + model + "_base"
        )
        assert b.contacts[k] == (side == "R")
    for g, name, m in zip(
        scene.camera, EYES, np.loadtxt(asset(CAM), delimiter=","), strict=True
    ):
        d = b.d.camera(name)
        R = d.xmat.reshape(3, 3)
        np.testing.assert_allclose(g.forward, -R[:, 2], atol=1e-6)
        np.testing.assert_allclose(g.up, -R[:, 1], atol=1e-6)
        np.testing.assert_allclose(g.pos, d.xpos, atol=1.0e-7)
        forward = np.array(g.forward)
        display_x = np.cross(forward, g.up)
        native = project(m, xyz)
        display = operator_pixels(native, m[:2])
        assert (xyz[1] - xyz[0]) @ display_x > 0
        assert native[1, 0] < native[0, 0] and display[1, 0] > display[0, 0]
        np.testing.assert_allclose(operator_pixels(display, m[:2]), native)
    np.testing.assert_array_equal(b.d.cam_xmat, mats)
    np.testing.assert_array_equal(b.observe(), q)
