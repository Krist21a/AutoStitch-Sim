"""Verify stereo framing using feedback motion, per-tick rays and rendered object IDs."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

from kinematics.chain import error
from simulation.backend import Backend
from simulation.scene_geometry import Scene
from simulation.sources import CAM, SCENE, asset
from simulation.views import VIEWS, camera, optics, options, stereo
from simulation.visibility import JawVisibility
from teleoperation.debug import Teleop

from .run import actual
from .scope import project


def pixels(b, jaws, rows, markers):
    """Independently compare the two7 projection and rendered segmentation."""
    points = jaws.points(b)
    uv, _ = jaws.measure(b)
    result = []
    with mj.Renderer(b.m, 960, 1080) as render:
        render.enable_segmentation_rendering()
        for i, label in enumerate(("left", "right")):
            c = camera(b, VIEWS[label])
            render.update_scene(b.d, camera=c, scene_option=options())
            optics(b.m, c, render.scene)
            frame = render.render()
            ids = np.where(frame[:, :, 1] == mj.mjtObj.mjOBJ_GEOM, frame[:, :, 0], -1)
            p = project(rows[i], points)
            x, y = np.rint(p).astype(int).T
            matches = [
                bool(0 <= u < 1080 and 0 <= v < 960 and ids[v, u] == k)
                for u, v, k in zip(x, y, jaws.ids, strict=True)
            ]
            mx, my = np.rint(project(rows[i], markers)).astype(int).T
            surface = [
                b.m.geom(int(k)).name if k >= 0 else "background" for k in ids[my, mx]
            ]
            result.append(
                dict(
                    center_match=matches,
                    leaf_pixels=[int((ids == k).sum()) for k in jaws.ids],
                    projection_delta_px=float(abs(p - uv[i]).max()),
                    marker_surface=surface,
                )
            )
    return result


def run(dst, speed, interrupt):
    dst.mkdir(parents=True, exist_ok=False)
    b = Backend()
    controller = Teleop(b)
    jaws = JawVisibility(b)
    rows = np.loadtxt(asset(CAM), delimiter=",", encoding="utf-8")
    scene = Scene(asset(SCENE).read_bytes())
    markers = np.stack([scene.world(f"Wound_R{i}")[:3, 3] for i in (1, 2, 3)])
    q0 = b.observe()
    eyes = b.d.cam_xpos.copy()
    ports = np.stack([b.d.site(s + "port").xpos for s in "LR"])
    start = pixels(b, jaws, rows, markers)
    counts = np.zeros((2, 4), int)
    last_hidden = 0
    max_rcm = np.zeros(2)
    min_gap = np.inf
    drift = 0.0
    stopped = None
    arrived = None
    with (dst / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as log:
        for i in range(2400):
            released = (interrupt and 260 <= i < 400) or arrived is not None
            msg = controller.update(set() if released else {ord("F")}, 0, speed)
            uv, first = jaws.measure(b)
            visible = first == jaws.ids
            counts += visible
            if not visible.all():
                last_hidden = i + 1
            rcm = np.array([actual(b, k)[1] for k in range(2)]) * 1000
            gap, pair = b.distance()
            q = b.observe()
            drift = max(drift, abs(q[:, 10] - q0[:, 10]).max())
            max_rcm = np.maximum(max_rcm, rcm)
            min_gap = min(min_gap, gap)
            print(
                json.dumps(
                    dict(
                        i=i,
                        held=not released,
                        q=q.tolist(),
                        cmd=controller.c.prev.tolist(),
                        rcm_mm=rcm.tolist(),
                        gap_mm=gap * 1000,
                        pair=pair,
                        msg=msg,
                        pixels=uv.tolist(),
                        first_geom=first.tolist(),
                        visible=visible.tolist(),
                    )
                ),
                file=log,
            )
            if msg or not b.valid(q) or gap < b.cfg["margin_m"] or max_rcm.max() > 0.1:
                raise ValueError((i, msg, pair, gap, rcm))
            if interrupt and i == 370:
                assert not controller.c.prev.any() and not controller.vel.any()
                stopped = q
            if interrupt and i == 399:
                np.testing.assert_array_equal(stopped, q)
            if arrived is None and controller.ready:
                arrived = i + 1
                settled = q
            if arrived is not None and i + 1 >= arrived + 50:
                np.testing.assert_array_equal(settled, q)
                break
        else:
            raise RuntimeError("Framing did not settle")
    np.testing.assert_array_equal(eyes, b.d.cam_xpos)
    np.testing.assert_array_equal(ports, [b.d.site(s + "port").xpos for s in "LR"])
    stereo(b, dst)
    final = pixels(b, jaws, rows, markers)
    residual = np.stack(
        [error(controller.frame_goals[k], actual(b, k)[0]) for k in range(2)]
    )
    pos = np.linalg.norm(residual[:, :3], axis=1) * 1000
    angles = np.rad2deg(np.linalg.norm(residual[:, 3:], axis=1))
    report = dict(
        speed=speed,
        interrupt=interrupt,
        ticks=i + 1,
        arrived_s=arrived * controller.c.dt,
        visible_from_s=(last_hidden + 1) * controller.c.dt,
        visible_samples=counts.tolist(),
        max_rcm_mm=max_rcm.tolist(),
        min_gap_mm=min_gap * 1000,
        max_grip_drift_rad=drift,
        tcp_error_mm=pos.tolist(),
        rotation_error_deg=angles.tolist(),
        initial=start,
        final=final,
    )
    (dst / "result.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8", newline="\n"
    )
    print(json.dumps(report), flush=True)
    assert all(
        all(entry["center_match"]) and entry["projection_delta_px"] < 1e-6
        for entry in final
    )
    assert all(
        name in ("Phantom_visual", "Phantom_skin_visual")
        for eye in final
        for name in eye["marker_surface"]
    )
    assert (
        last_hidden < arrived
        and pos.max() <= 0.02
        and angles.max() <= 0.06
        and drift < 1e-7
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for label, speed, interrupt in [
        ("fast", 2, False),
        ("slow", 1, False),
        ("resume", 2, True),
    ]:
        run(root / label, speed, interrupt)
