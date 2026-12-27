"""Independent optical check and a hold-to-move exercise in the offline simulator."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from simulation.backend import Backend
from simulation.scene_geometry import Scene
from simulation.sources import CAM, SCENE, asset
from simulation.views import VIEWS, camera, optics, options, stereo
from teleoperation.debug import Teleop

from .run import actual


def project(row, points):
    """vision_run.m pinhole convention, origin at the top-left pixel center."""
    width, height, fov = row[:3]
    w = row[3:].reshape(3, 4)
    xyz = (points - w[:, 3]) @ w[:, :3] @ np.diag([-1, -1, 1])
    if np.any(xyz[:, 2] <= 0):
        raise ValueError("Point behind sensor")
    f = max(width, height) / (2 * np.tan(fov / 2))
    return (row[:2] - 1) / 2 + f * xyz[:, :2] / xyz[:, 2:]


def raster(b, rows, dst):
    # Isolated diagnostic scene. Markers never enter the working model or stereo images.
    source = Scene(asset(SCENE).read_bytes())
    points = np.stack([source.world(f"Wound_R{i}")[:3, 3] for i in (1, 2, 3)])
    errors = []
    for label, row in zip(("left", "right"), rows, strict=True):
        width, height = map(int, row[:2])
        c = camera(b, VIEWS[label])
        with mj.Renderer(b.m, height, width) as render:
            render.update_scene(b.d, camera=c, scene_option=options())
            scene = render.scene
            optics(b.m, c, scene)
            scene.ngeom = 0
            for p, color in zip(points, np.eye(3)):
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_SPHERE,
                    np.full(3, 0.0006),
                    p,
                    np.eye(3).ravel(),
                    np.r_[color, 1].astype(np.float32),
                )
                geom.emission = 1
                geom.specular = 0
                scene.ngeom += 1
            rgb = render.render()
        Image.fromarray(rgb).save(dst / f"diagnostic-{label}.png")
        centers = []
        for k in range(3):
            mask = (rgb[:, :, k] > 200) & (np.delete(rgb, k, axis=2).max(axis=2) < 60)
            if not mask.any():
                raise ValueError(f"Marker {k} missing in {label}")
            centers.append(np.argwhere(mask).mean(axis=0)[::-1])
        errors.extend(np.linalg.norm(centers - project(row, points), axis=1).tolist())
    return errors


def verify(dst):
    dst.mkdir(parents=True, exist_ok=False)
    b = Backend()
    rows = np.loadtxt(asset(CAM), delimiter=",", encoding="utf-8")

    def capture(label):
        folder = dst / label
        folder.mkdir()
        stereo(b, folder)
        pts = np.stack([b.d.site(s + "tcp").xpos for s in "LR"])
        return np.stack([project(row, pts) for row in rows])

    before = capture("initial")
    errors = raster(b, rows, dst)
    teleop = Teleop(b)
    with (dst / "motion.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for i in range(440):
            keys = {ord("A")} if i < 400 else set()
            msg = teleop.update(keys, 1, 1)
            rcm = [actual(b, k)[1] * 1000 for k in range(2)]
            gap, pair = b.distance()
            print(
                json.dumps(
                    dict(
                        step=i,
                        q=b.observe().tolist(),
                        rcm_mm=rcm,
                        gap_mm=1000 * gap,
                        pair=pair,
                        msg=msg,
                    )
                ),
                file=log,
            )
            if msg:
                raise RuntimeError(msg)
    after = capture("moved")
    trace = [
        json.loads(line)
        for line in (dst / "motion.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    summary = dict(
        initial_tcp_px=before.tolist(),
        moved_tcp_px=after.tolist(),
        marker_error_px=errors,
        max_rcm_mm=np.max([v["rcm_mm"] for v in trace], axis=0).tolist(),
        min_gap_mm=min(v["gap_mm"] for v in trace),
    )
    text = json.dumps(summary, indent=2)
    (dst / "result.json").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    if (
        max(errors) >= 1
        or np.any(after < 0)
        or np.any(after >= rows[:, None, :2])
        or np.any(teleop.c.prev)
    ):
        raise RuntimeError("Check pixel projections, stereo visibility and braking")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
