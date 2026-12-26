import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .backend import Backend


def camera(b, i):
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    if i in (7, 8):
        # Focus once on the carriage. Orbiting or switching views never moves the model.
        side = "LR"[i - 7]
        flange = b.d.body(side + "6")
        outward = flange.xmat.reshape(3, 3) @ np.array(
            [1.0 if side == "L" else -1.0, 0.4, 0.8]
        )
        c.lookat[:] = b.d.geom(side + "housing_Si").xpos
        c.distance = 0.265
        c.azimuth = np.rad2deg(np.arctan2(-outward[1], -outward[0]))
        c.elevation = -np.rad2deg(np.arcsin(outward[2] / np.linalg.norm(outward)))
        return c
    l, r = [b.d.site(s + "tcp").xpos for s in "LR"]
    p = (l + r) / 2
    center = [0, -0.16, 0.922]
    xyz, c.distance, c.azimuth, c.elevation = [
        (center, 1.49, 97, -12),
        (center, 1.54, 90, -4),
        (center, 1.58, 0, -8),
        (center, 1.52, 90, -89),
        (p + [0, 0, 0.012], 0.124, 90, -49),
        (l, 0.076, 110, -18),
        (r, 0.076, 70, -18),
    ][i]
    c.lookat[:] = xyz
    return c


def options():
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = 0
    opt.geomgroup[3] = 0
    opt.sitegroup[4] = 0
    return opt


def snapshots(directory):
    b = Backend()
    opt = options()
    dst = Path(directory)
    dst.mkdir(parents=True, exist_ok=False)
    config = {}
    with mj.Renderer(b.m, 720, 1280) as render:
        for i, n in enumerate(
            [
                "bench",
                "front",
                "side",
                "top",
                "close",
                "left",
                "right",
                "axes",
                "open",
                "closed",
                "inside",
                "mount-L",
                "mount-R",
            ]
        ):
            if i == 7:
                opt.frame = mj.mjtFrame.mjFRAME_BODY
            if 8 <= i <= 10:
                opt.frame = 0
                q = b.observe()
                q[:, 10] = 0.55 if i == 8 else 0.0
                b.set(q)
            if i == 10:
                for s in "LR":
                    for j in ("shell_left", "shell_right"):
                        b.m.geom(s + j).rgba[3] = 0
            if i >= 11:
                b.reset()
                for s in "LR":
                    for j in ("shell_left", "shell_right"):
                        b.m.geom(s + j).rgba[3] = 1
                c = camera(b, i - 4)
            else:
                c = camera(b, i if i < 7 else (0 if i in [7, 10] else 4))
            config[n] = [
                c.lookat.tolist(),
                c.distance,
                c.azimuth,
                c.elevation,
                b.observe().tolist(),
            ]
            render.update_scene(b.d, camera=c, scene_option=opt)
            Image.fromarray(render.render()).save(dst / (n + ".png"))
    (dst / "views.json").write_text(json.dumps(config))


if __name__ == "__main__":
    import sys

    snapshots(sys.argv[1])
