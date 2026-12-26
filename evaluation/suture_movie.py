"""Render a labelled review from real logged simulation states, not controller input."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from simulation.suture import PadBench
from simulation.views import VIEWS, camera, optics, options

LABELS = {
    "Index R": "右手移至下一针",
    "Aim R": "双目对准进针点",
    "Drive R": "右手沿针弧穿垫",
    "Align L": "左手对准针尖侧",
    "Approach L": "左手靠近针体",
    "Receive L": "左手夹紧接针",
    "Release R": "右手松针",
    "Withdraw R": "右手撤离",
    "Clear R": "右手让开引线路径",
    "Draw L": "左手出针引线",
    "Lift L": "左手提针",
    "Reorient L": "左手调整交回姿态",
    "Aim return": "双目核对回交位置",
    "Align R": "右手对准针尾侧",
    "Approach R": "右手靠近针体",
    "Return R": "左手交回，右手夹紧",
    "Release L": "左手松针",
    "Withdraw L": "左手撤离",
    "Clear L": "左手回到待机位",
    "Reset R": "右手转回进针姿态",
}
WHITE = "#f6fafb"
GRAY = "#adbfcb"
MINT = "#73e4cc"
FPS = 25
STRIDE = 16


@lru_cache(None)
def font(size, bold):
    name = "Noto Sans CJK SC" + (":style=Bold" if bold else "")
    path = subprocess.check_output(["fc-match", "-f", "%{file}", name], text=True)
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


def panel(main, scope, row):
    """Chinese labels, simulation clock and sampled loads, no extrapolation."""
    page = Image.new("RGB", (1600, 900), "#101e2a")
    d = ImageDraw.Draw(page)

    def text(x, y, string, size=24, fill=WHITE, bold=False, anchor="lm"):
        d.text((x, y), string, font=font(size, bold), fill=fill, anchor=anchor)

    num, action = row["command_phase"].split(" ", 1)
    done = row["phase"] == "Done"
    label = LABELS[action] if not done else "三针完成，右手持针"
    text(24, 42, "AutoStitch", 35, MINT, True)
    text(247, 44, "双臂连续缝合", 31, WHITE, True)
    text(596, 44, f"第 {num} / 3 针", 26, MINT, True)
    text(781, 44, label, 26, WHITE, True)
    text(1576, 44, "MuJoCo   /   离线仿真回放   ·   4×", 22, GRAY, False, "rm")
    page.paste(main, (24, 86))
    d.rectangle((1128, 86, 1575, 805), fill="#1b3040")
    text(1148, 116, "内窥镜   /   左眼", 22, WHITE, True)
    text(1558, 116, "同一仿真时刻", 18, GRAY, False, "rm")
    page.paste(scope.resize((448, 398), Image.Resampling.LANCZOS), (1128, 147))
    force = np.array(row["load_n"]).reshape(2, 2)
    for k, (x, name) in enumerate(((1148, "左手  UR5"), (1360, "右手  UR5e"))):
        held = force[k].min() > 0.005
        text(x, 579, name, 21, GRAY)
        text(x, 618, "夹持" if held else "未夹持", 27, MINT if held else WHITE, True)
        for a, value in enumerate(force[k]):
            left = x + a * 91
            d.line((left, 650, left + 81, 650), fill="#385061", width=5)
            if value > 0:
                d.line(
                    (left, 650, left + 81 * min(1, value / 0.5), 650),
                    fill=MINT,
                    width=5,
                )
    text(1148, 687, "双叶虚拟载荷    每条满格 0.5 N", 18, GRAY)
    d.line((1148, 710, 1555, 710), fill="#385061", width=1)
    v = row["visual"]
    text(1148, 740, "最近双目观测", 19, GRAY)
    if v:
        text(
            1556,
            740,
            f"{len(v['markers'])} 个色标   /   {v['rms_px']:.2f} px",
            19,
            WHITE,
            False,
            "rm",
        )
        text(1148, 778, "观测时最大位置残差", 19, GRAY)
        text(1556, 778, f"{v['residual_mm']:.3f} mm", 23, MINT, True, "rm")
    else:
        text(1556, 740, "等待曝光", 19, WHITE, False, "rm")
    text(24, 848, f"仿真时间   {row['sim_s']:06.2f} s", 23, WHITE)
    text(335, 848, "操作者视角", 22, GRAY)
    for x, color, caption in (
        (519, "#ff2854", "针尖"),
        (650, "#f65ee0", "针尾"),
        (782, "#609bff", "缝线"),
    ):
        d.ellipse((x, 840, x + 16, 856), fill=color)
        text(x + 28, 848, caption, 22, GRAY)
    text(1130, 848, "穿垫并引线", 21, GRAY)
    text(1555, 848, f"{row['material']['complete']} / 3", 22, WHITE, True, "rm")
    for i in range(3):
        left = 1271 + 71 * i
        d.rounded_rectangle(
            (left, 843, left + 62, 853),
            5,
            fill=MINT if i < row["material"]["complete"] else "#3d5360",
        )
    return page


def render(folder, preview=False):
    if not preview:
        status = json.loads((folder / "audit.json").read_text())
        if not status["passed"]:
            raise ValueError("Re-run audit before export")
    b = PadBench()
    cam = camera(b, VIEWS["close"])
    cam.distance = 0.081
    eye = camera(b, VIEWS["left"])
    opt = options()
    movie = folder / "demo.mp4"
    writer = None
    if not preview:
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1600x900",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "fast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(movie),
            ],
            stdin=subprocess.PIPE,
        )
    total = 0
    try:
        with mj.Renderer(b.m, 960, 1080) as view, (folder / "steps.jsonl").open() as f:
            for i, line in enumerate(f):
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                wire = np.array(row["wire"])
                b.pad.step(wire, 0.01)
                if preview:
                    if (
                        i not in (0, 1200, 2400, 3050, 4500, 7000, 12000, 18300, 24500)
                        and row["phase"] != "Done"
                    ):
                        continue
                elif i % STRIDE and row["phase"] != "Done":
                    continue
                # Display-only reconstruction from logged samples. Never
                # call the servo, change the free body, or synthesize a pose.
                b.set(np.asarray(row["q"]))
                idx = b.m.body("needle").mocapid[0]
                b.d.mocap_pos[idx] = wire[:3]
                b.d.mocap_quat[idx] = wire[3:]
                mj.mj_forward(b.m, b.d)
                b.draw_material()
                view.update_scene(b.d, camera=cam, scene_option=opt)
                view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                main = Image.fromarray(view.render()[120:840])
                view.update_scene(b.d, camera=eye, scene_option=opt)
                optics(b.m, eye, view.scene)
                scope = Image.fromarray(view.render())
                page = panel(main, scope, row)
                if preview or row["phase"] == "Done" or i == 2400:
                    page.save(folder / f"review-{i}.png")
                if writer:
                    writer.stdin.write(page.tobytes())
                    total += 1
                    if total % 200 == 0:
                        print(i, total, flush=True)
        if writer:
            for _ in range(2 * FPS):
                writer.stdin.write(page.tobytes())
            print(movie, total + 2 * FPS, "frames, including 2 s final hold")
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    render(args.folder, args.preview)
