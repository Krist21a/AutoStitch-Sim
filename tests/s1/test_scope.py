"""Check the static source, compiled model and rendered camera in separate frames."""

import mujoco as mj
import numpy as np
import pytest

from simulation.backend import Backend
from simulation.scene_geometry import EYES, SUPPORT, Scene
from simulation.sources import PORTABLE, CAM, SCENE, asset
from simulation.views import VIEWS, camera, optics, options, viewport


pytestmark = pytest.mark.skipif(
    PORTABLE, reason="Independent comparison requires the original source bundle"
)


@pytest.fixture(scope="module")
def rig():
    return Backend(), Scene(asset(SCENE).read_bytes())


def test_scope_assembly(rig):
    b, scene = rig
    m, d = b.m, b.d
    arms = {i for i in np.flatnonzero(m.geom_group == 3) if m.geom(i).name[0] in "LR"}
    for part in SUPPORT:
        name = "scope_" + part
        frame = scene.world("Scope_" + part)
        np.testing.assert_allclose(d.geom(name).xpos, frame[:3, 3], atol=1e-10)
        np.testing.assert_allclose(
            d.geom(name).xmat.reshape(3, 3), frame[:3, :3], atol=1e-10
        )
    for part in [*SUPPORT, "ecm_0", "ecm_1", "ecm_2"]:
        idx = m.geom("scope_" + part).id
        assert {i for i, j in b.pairs if j == idx} == arms
    # Clamp faces meet the actual tabletop. Pedestals are independent.
    top = m.geom("bench").size[2] + d.geom("bench").xpos[2]
    np.testing.assert_allclose(
        top,
        d.geom("scope_clamp_upper").xpos[2] - m.geom("scope_clamp_upper").size[2],
        atol=1e-8,
    )
    np.testing.assert_allclose(top, 0.576, atol=1e-8)
    n = "L4_visual_ECM"
    mesh_id = m.geom(n).dataid[0]
    start = m.mesh_vertadr[mesh_id]
    verts = m.mesh_vert[start : start + m.mesh_vertnum[mesh_id]]
    assert len(verts) == 308 and m.mesh_facenum[mesh_id] == 612
    world = verts @ d.geom(n).xmat.reshape(3, 3).T + d.geom(n).xpos
    axis = d.geom("scope_grip").xmat.reshape(3, 3)[:, 2]
    np.testing.assert_allclose(axis, [0, -0.5, -np.sqrt(0.75)], atol=1e-7)
    along = (world - d.cam_xpos.mean(axis=0)) @ axis
    assert 0.536 < np.ptp(along) < 0.538
    assert -0.0223 < along.max() < -0.0220


def test_sensor_projection(rig):
    b, src = rig
    state = b.d.qpos.copy()
    rows = np.loadtxt(asset(CAM), delimiter=",")
    scene = mj.MjvScene(b.m, maxgeom=3000)
    for label, alias, row in zip(("left", "right"), EYES, rows, strict=True):
        c = camera(b, VIEWS[label])
        (w, h), (_, angle, near, far), T = src.eye(alias)
        assert b.m.camera(c.fixedcamid).name == alias
        np.testing.assert_allclose(
            row, np.r_[w, h, angle, T[:3].ravel()], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(b.m.cam_resolution[c.fixedcamid], [1080, 960])
        mj.mjv_updateScene(b.m, b.d, options(), None, c, mj.mjtCatBit.mjCAT_ALL, scene)
        optics(b.m, c, scene)
        for e in scene.camera:
            np.testing.assert_allclose(e.pos, T[:3, 3], atol=1e-7)
            np.testing.assert_allclose(e.up, T[:3, 1], atol=1e-7)
            np.testing.assert_allclose(e.forward, T[:3, 2], atol=1e-7)
            np.testing.assert_allclose([e.frustum_near, e.frustum_far], [near, far])
            np.testing.assert_allclose(
                e.frustum_top / near, np.tan(angle / 2) * h / w, rtol=1e-6
            )
        for width, height in [(1920, 1080), (900, 1400), (1080, 960)]:
            rect = viewport(b.m, c, width, height)
            assert 0 < rect.width <= width and 0 < rect.height <= height
            assert abs(rect.width - rect.height * w / h) < 1
            assert 0 <= width - rect.width - 2 * rect.left <= 1
            assert 0 <= height - rect.height - 2 * rect.bottom <= 1
    np.testing.assert_array_equal(b.d.qpos, state)


def test_side_by_side(rig):
    from simulation.views import side_by_side

    b, source = rig
    scene = mj.MjvScene(b.m, maxgeom=3000)
    c = camera(b, VIEWS["stereo"])
    mj.mjv_updateScene(b.m, b.d, options(), None, c, mj.mjtCatBit.mjCAT_ALL, scene)
    optics(b.m, c, scene)
    side_by_side(b, scene)
    assert scene.stereo == mj.mjtStereo.mjSTEREO_SIDEBYSIDE
    assert source.eye(EYES[0])[:2] == source.eye(EYES[1])[:2]
    for eye, name in zip(scene.camera, EYES, strict=True):
        T = source.world(name)
        np.testing.assert_allclose(eye.pos, T[:3, 3], atol=1e-7)
        np.testing.assert_allclose(eye.forward, T[:3, 2], atol=1e-7)
        np.testing.assert_allclose(eye.up, T[:3, 1], atol=1e-7)
    box = viewport(b.m, c, 1440, 810, pair=True)
    assert (box.width, box.height, box.bottom) == (1440, 640, 85)
    optics(b.m, camera(b, VIEWS["bench"]), scene)
    assert scene.stereo == mj.mjtStereo.mjSTEREO_NONE
