"""Render the installed assembly in world coordinates with model labels."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from evaluation.suture_movie import font
from simulation.mounts import CONFIGS, INSTALLED, REFERENCE
from simulation.sources import baseline
from simulation.suture import PadBench
from simulation.views import camera, options


def diagram(folder, mounting=INSTALLED):
    folder.mkdir(exist_ok=True, parents=True)
    bench = PadBench(CONFIGS[mounting])
    W, H = 1920, 1080
    spec = baseline()["arms"]
    with mj.Renderer(bench.m, H, W) as render:
        for front in [True, False]:
            cam = camera(bench, 0)
            cam.azimuth = 90 if front else 270
            cam.elevation = -12 if front else -16
            cam.distance = 1.66 if front else 2.05
            cam.lookat[:] = [0, -0.22, 0.60]
            render.update_scene(bench.d, camera=cam, scene_option=options())
            page = Image.new("RGB", (W, H + 164), "#102335")
            page.paste(Image.fromarray(render.render()), (0, 100))
            render.enable_segmentation_rendering()
            seg = render.render()
            render.disable_segmentation_rendering()
            draw = ImageDraw.Draw(page)

            def text(
                x, y, label, size, color="#ecf4fa", anchor="lm", bold=False, draw=draw
            ):
                draw.text(
                    (x, y), label, anchor=anchor, fill=color, font=font(size, bold)
                )

            text(50, 50, "AutoStitch    /    当前仿真安装", 38, bold=True)
            text(
                W - 50,
                50,
                "从缝合垫一侧看向底座    ·    世界 −Y → +Y"
                if front
                else "从底座一侧看向缝合垫    ·    世界 +Y → −Y",
                30,
                anchor="rm",
            )
            for k, side in enumerate("LR"):
                left = (bench.d.body(side + "base").xpos[0] < 0) == front
                root = bench.m.body(side + "base").id
                ids = []
                for gid in range(bench.m.ngeom):
                    body = bench.m.geom_bodyid[gid]
                    while body and body != root:
                        body = bench.m.body_parentid[body]
                    if body == root:
                        ids.append(gid)
                y, x = np.where(
                    (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM) & np.isin(seg[:, :, 0], ids)
                )
                edge = x.min() if left else x.max()
                col = edge + (36 if left else -36)
                row = int(np.median(y[x == col])) + 100
                assert seg[row - 100, col, 0] in ids
                identity = spec[side]
                assert bench.specs[side]["model"] == identity["model"]
                model = {"ur5": "UR5", "ur5e": "UR5e"}[identity["model"]]
                color = ["#1462ae", "#007768"][k]
                start = 40 if left else W - 370
                top = 566 if front else 240
                target = (start + 165, top if front else top + 206)
                draw.line(
                    [target, (target[0], row), (col, row)],
                    fill=color,
                    width=6,
                    joint="curve",
                )
                for size, fill in ((17, "white"), (11, color)):
                    draw.ellipse(
                        (col - size, row - size, col + size, row + size), fill=fill
                    )
                draw.rounded_rectangle(
                    (start, top, start + 330, top + 206), radius=19, fill="#102335"
                )
                draw.rounded_rectangle(
                    (start + 20, top + 17, start + 29, top + 87),
                    radius=4,
                    fill=["#7bbdff", "#65e2bf"][k],
                )
                text(start + 48, top + 50, model, 63, bold=True)
                text(
                    start + 25,
                    top + 117,
                    ("操作者左手  ·  L" if k == 0 else "操作者右手  ·  R"),
                    27,
                    ["#a7d6ff", "#85efd5"][k],
                )
                x_mm = bench.d.body(side + "base").xpos[0] * 1000
                text(start + 25, top + 166, f"底座 X = {x_mm:+.0f} mm", 26)
                print(front, side, model, x_mm, col, row)
            text(
                50,
                H + 132,
                "MuJoCo    /    型号按场景底座及对应 URDF 标注，以缝合垫一侧为观察基准",
                25,
            )
            text(
                W - 50,
                H + 132,
                "世界 +X 向右  →" if front else "←  世界 +X 向左",
                26,
                anchor="rm",
            )
            page.save(
                folder / ("installation.png" if front else "installation-rear.png")
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args()
    diagram(args.folder, REFERENCE if args.reference else INSTALLED)
