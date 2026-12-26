import json
from pathlib import Path

import mujoco as mj
from PIL import Image

from .backend import Backend


def camera(b, i):
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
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
            ]
        ):
            if i == 7:
                opt.frame = mj.mjtFrame.mjFRAME_BODY
            if i >= 8:
                opt.frame = 0
                q = b.observe()
                q[:, 10] = 0.55 if i == 8 else 0.0
                b.set(q)
            if i == 10:
                for s in "LR":
                    for j in ("shell_left", "shell_right"):
                        b.m.geom(s + j).rgba[3] = 0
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
