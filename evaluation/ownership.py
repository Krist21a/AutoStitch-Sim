"""Pair independent whole-system renders with native stereo and contact loads."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from evaluation.suture_movie import GRAY, MINT, WHITE, font
from evaluation.suture_setup import Setup, show_line
from simulation.views import VIEWS, camera, optics, options


def trace_arms(model, scene):
    # Apply tints to the witness camera's temporary scene only.
    roots = {
        model.body(s + "base").id: np.array(rgb)
        for s, rgb in (("L", (0.19, 0.54, 1.0)), ("R", (0.08, 0.82, 0.63)))
    }
    for geom in scene.geoms[: scene.ngeom]:
        if geom.objtype != mj.mjtObj.mjOBJ_GEOM or geom.objid < 0:
            continue
        parent = model.geom_bodyid[geom.objid]
        while parent and parent not in roots:
            parent = model.body_parentid[parent]
        if parent in roots:
            geom.rgba[:3] = 0.34 * geom.rgba[:3] + 0.66 * roots[parent]


def export(folder):
    if not json.loads((folder / "audit.json").read_text(encoding="utf-8"))["passed"]:
        raise ValueError("S7 audit required")
    cfg = Setup(folder)
    b = cfg.bench()
    events = json.loads((folder / "audit.json").read_text(encoding="utf-8"))["rows"][0]
    steps = [
        round(np.mean(events[key]) / 16) * 16 for key in ("tip_steps", "tail_steps")
    ]
    l, r = cfg.native
    page = Image.new("RGB", (1792, 1080), "#101e2a")
    draw = ImageDraw.Draw(page)

    def label(x, y, txt, size=22, color=WHITE, anchor="lm"):
        draw.text((x, y), txt, anchor=anchor, fill=color, font=font(size, True))

    label(22, 34, "AutoStitch    /    第一针     ·     同一时刻对照", 29)
    label(
        1770,
        34,
        "蓝色   UR5  左手        绿色   UR5e  右手     ·     仅整机图按底座所属链着色",
        20,
        GRAY,
        "rm",
    )
    label(24, 86, f"F1  整机     ·     左 {r}    /    右 {l}", 21)
    for x, name in ((692, "原始左眼"), (1240, "原始右眼")):
        label(x, 86, name + f"     ·     左 {l}    /    右 {r}", 21)
    count = 0
    with (
        mj.Renderer(b.m, 900, 1600) as bench,
        mj.Renderer(b.m, 960, 1080) as sensor,
        (folder / "steps.jsonl").open(encoding="utf-8") as stream,
    ):
        for row in map(json.loads, stream):
            wire = np.asarray(row["wire"])
            b.pad.step(wire, 0.01)
            if row["step"] not in steps:
                continue
            if row["command_phase"] != ("1 Drive " + cfg.D, "1 Draw " + cfg.R)[count]:
                raise ValueError("Witness steps apply only to the recorded S7 run")
            b.set(np.array(row["q"]))
            idx = b.m.body("needle").mocapid[0]
            b.d.mocap_pos[idx] = wire[:3]
            b.d.mocap_quat[idx] = wire[3:]
            mj.mj_forward(b.m, b.d)
            show_line(b, row)
            y = 112 + 480 * count
            bench.update_scene(
                b.d, camera=camera(b, VIEWS["bench"]), scene_option=options()
            )
            trace_arms(b.m, bench.scene)
            page.paste(
                Image.fromarray(bench.render()).resize(
                    (640, 360), Image.Resampling.LANCZOS
                ),
                (24, y),
            )
            for k, eye in enumerate(("left", "right")):
                c = camera(b, VIEWS[eye])
                sensor.update_scene(b.d, camera=c, scene_option=options())
                optics(b.m, c, sensor.scene)
                page.paste(
                    Image.fromarray(sensor.render()).resize(
                        (522, 464), Image.Resampling.LANCZOS
                    ),
                    (692 + 548 * k, y),
                )
            held = np.array(row["load_n"]).reshape(2, 2)
            if (held.min(axis=1) > 0.005).tolist() != [
                count == b.driver,
                count != b.driver,
            ]:
                raise ValueError("Unexpected load")
            label(
                24,
                y + 393,
                ("左手 UR5", "右手 UR5e")[b.driver ^ count]
                + (" 持针穿刺", " 拔针引线")[count],
                25,
                MINT,
            )
            label(663, y + 393, f"{row['sim_s']:.2f} s", 22, GRAY, "rm")
            label(
                24,
                y + 438,
                "双叶载荷     UR5    %.3f / %.3f N      UR5e    %.3f / %.3f N"
                % tuple(held.ravel()),
                19,
            )
            count += 1
            if count == 2:
                break
    if count != 2:
        raise ValueError("Missing frames")
    page.save(folder / "ownership.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    export(p.parse_args().folder)
