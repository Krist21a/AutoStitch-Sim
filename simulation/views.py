import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from .backend import Backend
from .scene_geometry import EYES

VIEWS = {"bench": 0, "close": 4, "left": 9, "right": 10, "scope": 11, "stereo": 12}


def viewport(m, c, width, height, pair=False):
    """Letterbox with the native sensor aspect ratio."""
    if c.type != mj.mjtCamera.mjCAMERA_FIXED:
        return mj.MjrRect(0, 0, width, height)
    w, h = m.cam_resolution[c.fixedcamid]
    count = 2 if pair else 1
    scale = min((width // count) / w, height / h)
    w, h = count * max(1, round(scale * w)), max(1, round(scale * h))
    return mj.MjrRect((width - w) // 2, (height - h) // 2, w, h)


def optics(m, c, scene):
    scene.stereo = mj.mjtStereo.mjSTEREO_NONE
    if c.type != mj.mjtCamera.mjCAMERA_FIXED:
        return
    # Keep the same angular frustum when applying sensor-specific clipping planes.
    near, far = m.cam_user[c.fixedcamid]
    for eye in scene.camera:
        ratio = near / eye.frustum_near
        eye.frustum_top *= ratio
        eye.frustum_bottom *= ratio
        eye.frustum_width *= ratio
        eye.frustum_center *= ratio
        eye.frustum_near = near
        eye.frustum_far = far
    scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0


def side_by_side(b, scene):
    # The native sensors share their frustum but have independent poses.
    # MuJoCo has just built both GL views from the left sensor with zero IPD.
    cid = b.m.camera(EYES[1]).id
    right = scene.camera[1]
    R = b.d.cam_xmat[cid].reshape(3, 3)
    right.pos[:] = b.d.cam_xpos[cid]
    right.forward[:] = -R[:, 2]
    right.up[:] = R[:, 1]
    scene.stereo = mj.mjtStereo.mjSTEREO_SIDEBYSIDE


def operator_scope(scene):
    """Display-only half-turn around each optical axis, preserving chirality.

    Apply exactly once after mjv_updateScene and optional side_by_side.
    Do not call from RGB capture or move the physical eyes.
    """
    for eye in scene.camera:
        eye.up[:] *= -1


def operator_pixels(uv, wh):
    """Native pixel centres to the roll-corrected operator display."""
    return np.asarray(wh) - 1 - np.asarray(uv)


def camera(b, i):
    c = mj.MjvCamera()
    mj.mjv_defaultCamera(c)
    if i == VIEWS["stereo"]:
        i = VIEWS["left"]
    if i in (9, 10):
        c.type = mj.mjtCamera.mjCAMERA_FIXED
        c.fixedcamid = b.m.camera(EYES[i - 9]).id
        return c
    if i == VIEWS["close"] and hasattr(b, "rows"):
        # Operator-side witness view. It does not enter the stereo estimator.
        c.lookat[:] = b.rows.mean(axis=0) + [0, 0, 0.003]
        c.distance, c.azimuth, c.elevation = 0.064, 88, -42
        return c
    if i == 11:
        c.lookat[:] = [0, -0.245, 0.877]
        c.distance, c.azimuth, c.elevation = 0.99, 9, -7
        return c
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
    center = [0, -0.22, 0.647]
    xyz, c.distance, c.azimuth, c.elevation = [
        (center, 1.79, 109, -11),
        (center, 1.79, 90, -4),
        (center, 1.79, 0, -8),
        ([0, -0.35, 0.79], 1.95, 90, -89),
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


def stereo(b, dst):
    """Render an unmodified pair at the current q, with no HUD or overlays."""
    info = {}
    for label in ("left", "right"):
        cam = camera(b, VIEWS[label])
        cid = cam.fixedcamid
        width, height = map(int, b.m.cam_resolution[cid])
        with mj.Renderer(b.m, height, width) as renderer:
            renderer.update_scene(b.d, camera=cam, scene_option=options())
            optics(b.m, cam, renderer.scene)
            Image.fromarray(renderer.render()).save(dst / f"scope-{label}.png")
        info[label] = dict(
            sensor=b.m.camera(cid).name,
            resolution=[width, height],
            W_R_mujoco=b.d.cam_xmat[cid].reshape(3, 3).tolist(),
            W_t_m=b.d.cam_xpos[cid].tolist(),
            fovy_deg=float(b.m.cam_fovy[cid]),
            clipping_m=b.m.cam_user[cid].tolist(),
        )
    (dst / "stereo.json").write_text(
        json.dumps(dict(q=b.observe().tolist(), eyes=info), indent=2)
    )


def snapshots(directory):
    b = Backend()
    opt = options()
    dst = Path(directory)
    dst.mkdir(parents=True, exist_ok=False)
    stereo(b, dst)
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
                "scope-mount",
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
                c = camera(b, 11 if n == "scope-mount" else i - 4)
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
            if i in (4, 5, 6, 8, 9, 11, 12):
                render.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            Image.fromarray(render.render()).save(dst / (n + ".png"))
    (dst / "views.json").write_text(json.dumps(config))


if __name__ == "__main__":
    import sys

    snapshots(sys.argv[1])
