import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from simulation.backend import Backend
from simulation.needle import RACK_R, Needle, arc, geometry, settings


def test_free_needle_grip_and_drop():
    config = settings()
    needle = Needle(config)
    assert needle.m.neq == 0 and needle.m.body("wire").mocapid[0] < 0
    c = np.array(config["center_m"])
    angle = config["grasp_angle_rad"]
    radius = np.linalg.norm(geometry()[2][0])
    p = c + RACK_R @ arc(radius, angle)
    z = np.array([0, 0, -1.0])
    n = np.array([-np.sin(angle), np.cos(angle), 0.0])
    w = np.column_stack([n, z, np.cross(n, z)])
    home = needle.d.qpos[:28].reshape(4, 7).copy()

    def move(g, height):
        poses = home.copy()
        for j, sign in enumerate((1, -1)):
            R = w @ Rotation.from_euler("z", sign * g / 2).as_matrix()
            poses[j, :3] = p - z * (config["grasp_y_m"] + height)
            poses[j, 3:] = np.roll(Rotation.from_matrix(R).as_quat(), 1)
        needle.advance(poses, 0.01)

    open_, hold = config["open_grip_rad"], config["hold_grip_rad"]
    for _ in range(20):
        move(open_, 0.0)
    assert needle.on_rack
    for g in np.linspace(open_, hold, 140):
        move(g, 0.0)
    for h in np.linspace(0, 0.006, 140):
        move(hold, h)
    assert min(needle.load[:2]) > 0.005 and not needle.rest
    assert needle.pose[2] > c[2] + 0.005
    for g in np.linspace(hold, open_, 140):
        move(g, 0.006)
    assert needle.rest and max(needle.load) == 0
    assert needle.pose[2] < c[2] + 0.001
    needle.reset()
    assert not needle.load.any() and not needle.rest


def test_collision_broadphase():
    b = Backend()
    for cut in (0.001, 0.012, 0.03):
        expected = {
            (i, j)
            for i, j in b.pairs
            if mj.mj_geomDistance(b.m, b.d, i, j, cut, None) < cut
        }
        assert {(i, j) for _, i, j, _ in b.distances(cut)} == expected
