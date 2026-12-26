import numpy as np
from scipy.spatial.transform import Rotation

from simulation.backend import Backend, baseline, init


def test_axes():
    b = Backend()
    rng = np.random.default_rng(260909)
    for _ in range(100):
        q = rng.uniform(*b.limits[:, :, :2].transpose(2, 0, 1))
        q[:, 10] = 0
        b.set(q)
        for k, (s, arm) in enumerate(baseline()["arms"].items()):
            T = np.eye(4)
            for i, A in enumerate(
                np.array(arm["scene_fixed_links"]).reshape(-1, 4, 4)[:10]
            ):
                T = T @ A
                j = b.m.joint(s + str(i + 1)).id
                np.testing.assert_allclose(b.d.xaxis[j], T[:3, 2], atol=1.0e-7)
                np.testing.assert_allclose(b.d.xanchor[j], T[:3, 3], atol=1.0e-7)
                if i == 6:
                    T[:3, 3] += T[:3, 2] * q[k, i]
                else:
                    T[:3, :3] = (
                        T[:3, :3] @ Rotation.from_rotvec([0, 0, q[k, i]]).as_matrix()
                    )
            np.testing.assert_allclose(
                T[:3, 3], b.d.site(s + "scene_arm_output").xpos, atol=1e-7
            )


def test_insertion():
    b = Backend()
    for s in "LR":
        p = b.d.body(s + "6")
        for x in np.linspace(0, 0.2, 201):
            q = init()
            q[:, 6] = x
            b.set(q)

            # Local flange frame. Screw and carriage nut share X/Z.
            def center(name):
                g = b.d.geom(s + name)
                return p.xmat.reshape(3, 3).T @ (g.xpos - p.xpos)

            assert (
                abs(center("guide_rail_01_06")[0] - center("linear_block_01_22")[0])
                < 0.0005
            )
            for j in [1, 2, 3, 4]:
                disk = b.d.body(s + "disk" + str(j))
                assert np.linalg.norm((disk.xpos - b.d.body(s + "7").xpos)) < 0.09
