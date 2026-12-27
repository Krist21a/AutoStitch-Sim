"""Render a labelled review from real logged simulation states, not controller input."""

import argparse
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluation.suture_setup import Setup, opposite_role, show_line
from simulation.views import (
    VIEWS,
    camera,
    optics,
    options,
)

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
    if os.name == "nt":
        fonts = Path(os.environ["WINDIR"]) / "Fonts"
        names = ("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc", "msyhbd.ttc")
        for filename in (*names, "simhei.ttf", "simsun.ttc"):
            path = fonts / filename
            if path.is_file():
                return ImageFont.truetype(str(path), size, index=0)
        raise RuntimeError("Install Microsoft YaHei or Chinese supplemental fonts.")
    name = "Noto Sans CJK SC" + (":style=Bold" if bold else "")
    path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", name], encoding="utf-8"
    )
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


def panel(left_eye, right_eye, row, driver=1, sites=(0, 1), external=False):
    """Chinese labels, simulation clock and sampled loads, no extrapolation."""
    page = Image.new("RGB", (1600, 900), "#101e2a")
    d = ImageDraw.Draw(page)

    def text(x, y, string, size=24, fill=WHITE, bold=False, anchor="lm"):
        d.text((x, y), string, font=font(size, bold), fill=fill, anchor=anchor)

    num, action = row["command_phase"].split(" ", 1)
    done = row["phase"] == "Done"
    labels = (
        LABELS
        if driver
        else {
            opposite_role(key): text.translate(str.maketrans("右左", "左右"))
            for key, text in LABELS.items()
        }
    )
    label = labels[action] if not done else "三针完成，" + "左右"[driver] + "手持针"
    names = ("UR5   左手", "UR5e   右手")
    tints = ("#8bd8ff", "#8af0cf")
    left = sites.index(1)
    text(24, 42, "AutoStitch", 35, MINT, True)
    text(247, 44, "双臂连续缝合", 31, WHITE, True)
    text(596, 44, f"第 {num} / 3 针", 26, MINT, True)
    text(781, 44, label, 26, WHITE, True)
    text(1576, 44, "MuJoCo   /   离线仿真回放   ·   4×", 22, GRAY, False, "rm")
    if external:
        page.paste(left_eye, (24, 106))
        page.paste(right_eye, (820, 106))
        text(24, 83, "整机 F1     ·     左侧 UR5e  右手", 18, tints[1], True)
        text(780, 83, "右侧 UR5  左手", 18, tints[0], True, "rm")
        text(820, 83, "缝合垫近景     ·     外部视角", 18, WHITE, True)
        text(1576, 83, "原始双目的视线与整机相对", 18, GRAY, False, "rm")
    # The sensor images have no painted labels, rotation, reflection or crop.
    for x, picture, eye in (
        () if external else ((24, left_eye, "左眼"), (820, right_eye, "右眼"))
    ):
        page.paste(picture.resize((756, 672), Image.Resampling.LANCZOS), (x, 106))
        text(x, 83, names[left], 18, tints[left], True)
        text(x + 378, 83, eye + "    /    原始方向", 18, GRAY, False, "mm")
        text(x + 756, 83, names[1 - left], 18, tints[1 - left], True, "rm")
    force = np.array(row["load_n"]).reshape(2, 2)
    for x, k, name in ((24, 1, "右手  UR5e"), (428, 0, "左手  UR5")):
        held = force[k].min() > 0.005
        text(x, 810, name, 22, WHITE, True)
        text(
            x + 176, 810, "夹持" if held else "未夹持", 21, MINT if held else GRAY, True
        )
        text(
            x, 852, f"双叶载荷   {force[k, 0]:.3f}   /   {force[k, 1]:.3f} N", 19, GRAY
        )
    text(820, 810, f"仿真时间   {row['sim_s']:06.2f} s", 21, WHITE)
    if row.get("thread"):
        text(1130, 810, f"针尾张力  {row['material']['tension_mN']:.3f} mN", 19, GRAY)
    v = row["visual"]
    text(
        820,
        852,
        f"最近双目观测残差   {v['residual_mm']:.3f} mm" if v else "等待双目曝光",
        19,
        GRAY,
    )
    text(
        1576,
        810,
        f"穿垫引线    {row['material']['complete']}  /  3",
        22,
        MINT,
        True,
        "rm",
    )
    for x, color, caption in (
        (1293, "#ff2854", "针尖"),
        (1395, "#f65ee0", "针尾"),
        (1497, "#609bff", "缝线"),
    ):
        d.ellipse((x, 845, x + 14, 859), fill=color)
        text(x + 24, 852, caption, 19, GRAY)
    return page


def render(folder, preview=False, external=None):
    if not preview:
        status = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        if not status["passed"]:
            raise ValueError("Re-run audit before export")
        if json.loads((folder / "setup.json").read_text(encoding="utf-8")).get(
            "dynamic_thread"
        ):
            thread = json.loads((folder / "thread.json").read_text(encoding="utf-8"))
            if not thread["passed"] or thread["ticks"] != status["ticks"]:
                raise ValueError("Unverified exterior contact")
    b = Setup(folder).bench()
    cam = camera(b, VIEWS["right"])
    eye = camera(b, VIEWS["left"])
    opt = options()
    size = (960, 1080)
    if external:
        from evaluation.ownership import trace_arms
        from simulation.mounts import INSTALLED

        if b.mounting != INSTALLED:
            raise ValueError("External labels require the installed configuration")
        eye, cam = (camera(b, VIEWS[name]) for name in ("bench", "close"))
        size = (672, 756)
    movie = external or folder / "demo.mp4"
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
        with (
            mj.Renderer(b.m, *size) as view,
            (folder / "steps.jsonl").open(encoding="utf-8") as f,
        ):
            for i, line in enumerate(f):
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                wire = np.array(row["wire"])
                b.pad.step(wire, 0.01)
                if preview:
                    if (
                        i not in (0, 1200, 2400, 3056, 4496, 7008, 12000, 18304, 24496)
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
                show_line(b, row)
                pair = []
                for sensor in (eye, cam):
                    view.update_scene(b.d, camera=sensor, scene_option=opt)
                    if external and sensor is cam:
                        view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
                    if external and sensor is eye:
                        trace_arms(b.m, view.scene)
                    optics(b.m, sensor, view.scene)
                    pair.append(Image.fromarray(view.render()))
                page = panel(*pair, row, b.driver, b.sites, bool(external))
                if not external and (
                    preview
                    or row["phase"] == "Done"
                    or i in (0, 1200, 2400, 4208, 7008)
                ):
                    page.save(folder / f"review-{i}.png")
                if external and preview:
                    page.save(external)
                    return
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
    parser.add_argument("--external", type=Path)
    args = parser.parse_args()
    render(args.folder, args.preview, args.external)
