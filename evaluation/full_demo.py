"""Join the two local simulation records with an explicit change of model."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from evaluation.suture_movie import GRAY, MINT, WHITE, font
from simulation.sources import sha


def render(folder):
    first, second = folder / "right", folder / "tie"

    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    info = load(second / "setup.json")
    test = load(second / "audit.json")
    if not (
        info["s7_result_sha256"] == sha(first / "result.json")
        and info["state_sha256"] == sha(second / "state.npz")
        and all(
            load(first / name)["passed"]
            for name in ("audit.json", "thread.json", "handedness.json")
        )
        and test["completed"]
        and test["release_verified"]
        and not test["fault"]
        and min(
            test["min_substep_candidate_gap_mm"],
            test["min_saved_surface_gap_mm"],
            test["min_saved_self_gap_mm"],
        )
        >= 0
    ):
        raise ValueError("Missing or inconsistent contact evidence")
    card = Image.new("RGB", (1600, 900), "#101e2a")
    draw = ImageDraw.Draw(card)

    def text(x, y, label, size, color=WHITE):
        draw.text((x, y), label, font=font(size, True), fill=color, anchor="lm")

    text(82, 100, "AutoStitch    /    原始双目    ·    仿真记录", 34, MINT)
    text(82, 229, "由三针穿垫切换到拉紧与绕线试验", 56)
    text(82, 338, "沿用本次针尾走过的 12 个孔位，重新初始化自由线段。", 32)
    text(82, 397, "假定已卸针并由送线夹接管，未模拟双臂换抓。", 32, GRAY)
    for i, (initial, final) in enumerate(
        zip(test["events"][0]["gap_mm"], test["events"][-1]["gap_mm"], strict=True)
    ):
        x = 82 + 480 * i
        draw.line((x, 536, x + 416, 536), fill="#416175", width=2)
        text(x, 590, f"第 {i + 1} 针    /    切口宽度", 26, GRAY)
        text(x, 674, f"{initial:.2f}   →   {final:.2f} mm", 40, MINT)
    text(82, 805, "右值取自松手后 2.4 秒的仿真状态。下段按仿真原速播放。", 26, GRAY)
    card.save(folder / "transition.png")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-n",
        "-loglevel",
        "error",
        "-i",
        str(first / "demo.mp4"),
        "-loop",
        "1",
        "-framerate",
        "25",
        "-t",
        "5",
        "-i",
        str(folder / "transition.png"),
        "-i",
        str(second / "demo.mp4"),
        "-filter_complex",
        "[0:v]setsar=1[a];[1:v]format=yuv420p,setsar=1[b];[2:v]setsar=1[c];[a][b][c]concat=n=3:v=1:a=0,fps=50[out]",
        "-map",
        "[out]",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-movflags",
        "+faststart",
        str(folder / "full.mp4"),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    render(ap.parse_args().folder)
