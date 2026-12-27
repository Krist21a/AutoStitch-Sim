"""Use the native axes for both eyes independently of robot assignments."""

import numpy as np
import mujoco as mj
from simulation.sources import baseline, CAM, asset
from simulation.views import (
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


def test_stereo_uses_native_sensors_and_unchanged_arm_bindings():
    b = PadBench()
    scene = mj.MjvScene(b.m, maxgeom=3000)
    cam = camera(b, VIEWS["stereo"])
    mats = b.d.cam_xmat.copy()
    q = b.observe()
    mj.mjv_updateScene(b.m, b.d, options(), None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
    optics(b.m, cam, scene)
    side_by_side(b, scene)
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
        np.testing.assert_allclose(g.up, R[:, 1], atol=1e-6)
        np.testing.assert_allclose(g.pos, d.xpos, atol=1.0e-7)
        forward = np.array(g.forward)
        display_x = np.cross(forward, g.up)
        native = project(m, xyz)
        assert (xyz[1] - xyz[0]) @ display_x < 0
        assert native[1, 0] < native[0, 0]
        # All three axes of the physical optical frame, including down.
        moved = project(m, xyz + display_x * 0.0002)
        assert np.all(moved[:, 0] > native[:, 0])
        moved = project(m, xyz + g.up * 0.0002)
        assert np.all(moved[:, 1] < native[:, 1])
    np.testing.assert_array_equal(b.d.cam_xmat, mats)
    np.testing.assert_array_equal(b.observe(), q)


def test_movie_preserves_left_and_right_sensor_rasters():
    from PIL import Image
    from evaluation.suture_movie import panel

    # Both axes carry non-symmetric patterns. The eyes have distinct colours.
    xy = np.indices((960, 1080), dtype=np.uint16)
    eyes = [
        Image.fromarray(
            np.stack((xy[0] // 5, xy[1] // 5, xy[0] * 0 + k), axis=-1).astype(np.uint8)
        )
        for k in (52, 231)
    ]
    row = dict(
        phase="1 Drive R",
        command_phase="1 Drive R",
        load_n=[0.0, 0.0, 0.1, 0.1],
        material=dict(complete=0),
        sim_s=0.0,
        visual=None,
    )
    page = panel(*eyes, row)
    for x, eye in zip((24, 820), eyes, strict=True):
        np.testing.assert_array_equal(
            np.asarray(page)[106:778, x : x + 756],
            np.asarray(eye.resize((756, 672), Image.Resampling.LANCZOS)),
        )
