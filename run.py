"""Cross-platform launcher for the offline AutoStitch simulations and reviews."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import webbrowser

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
INSTALLED = ("--config", "configs/installed.yaml")
UPRIGHT = (*INSTALLED, "--layout", "upright")
STEREO = ("--view", "stereo")
BENCH = ("--config", "configs/bench.yaml", *STEREO)
SIMULATIONS = {
    "s0": ("simulation.smoke", "--viewer"),
    "s1": ("simulation.inspect_robot", *UPRIGHT),
    "s2": ("teleoperation.debug", *UPRIGHT),
    "s25": ("teleoperation.debug", *UPRIGHT, *STEREO),
    "s3": ("teleoperation.transfer", *BENCH),
    "s4": ("teleoperation.vision", *BENCH),
    "s5": ("teleoperation.mechanics", *BENCH),
    "s6": ("teleoperation.stitch", *BENCH),
    "s7": ("teleoperation.suture", *UPRIGHT, *STEREO, "--pad", "flex"),
    "s7-s8": ("teleoperation.suture", *UPRIGHT, *STEREO, "--pad", "flex", "--continuous"),
    "preview-s8": ("evaluation.finish_view", *UPRIGHT, "--pad", "flex", "--continuous"),
    "audit-s7-s8": ("evaluation.finish",),
    "report-s7-s8": ("evaluation.finish_report",),
    "s7-left": ("teleoperation.suture_left", *UPRIGHT, *STEREO, "--pad", "flex"),
    "s7-original": ("teleoperation.suture", *BENCH),
    "s8": ("teleoperation.tie", "--pad", "flex"),
}
MOVIES = {
    "full-demo": ("review/full.mp4", "S7 + S8"),
    "s8-demo": ("review/tie/demo.mp4", "S8 contact"),
    "demo": ("review/right/demo.mp4", "S7 simulation review 4x"),
    "demo-left": ("review/left/demo.mp4", "S7 simulation review 4x"),
    "demo-original": ("runs/s7/demo.mp4", "S7 simulation review 4x"),
}


def environment():
    env = os.environ.copy()
    env.setdefault("AUTOSTITCH_PORTABLE", "1")
    env.update(OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for key in ("UV", "PIP", "NUMBA"):
        env[key + "_CACHE_DIR"] = str(ROOT / ".cache" / key.lower())
    return env


def review(mode, args):
    if mode == "review":
        path = ROOT / "review/index.html"
    else:
        default, title = MOVIES[mode]
        path = ROOT / (args[0] if args else default)
    if not path.is_file():
        print(f"Missing local review: {path}. See docs/INSTALLED.md.", file=sys.stderr)
        return 1
    if mode != "review" and (player := shutil.which("ffplay")):
        return subprocess.call(
            [
                player,
                "-hide_banner",
                "-loglevel",
                "error",
                "-autoexit",
                "-window_title",
                "AutoStitch | " + title,
                "-i",
                str(path),
            ],
            cwd=ROOT,
        )
    if mode != "review" and path.suffix.lower() != ".mp4":
        print("Install ffplay to open non-MP4 files.", file=sys.stderr)
        return 1
    if not webbrowser.open(path.resolve().as_uri()):
        print(f"Open this file manually: {path}", file=sys.stderr)
        return 1
    return 0


def main(args):
    mode = args[0] if args else "s1"
    if mode in SIMULATIONS:
        python = VENV if VENV.is_file() else sys.executable
        return subprocess.call(
            [str(python), "-m", *SIMULATIONS[mode], *args[1:]],
            cwd=ROOT,
            env=environment(),
        )
    if mode == "review" or mode in MOVIES:
        return review(mode, args[1:])
    help_requested = mode in ("-h", "--help")
    modes = "|".join((*SIMULATIONS, "review", *MOVIES))
    print(
        f"Usage: python run.py [{modes}] [options]\n"
        "Default: s1. Pass --help after a simulation name for its options.",
        file=sys.stdout if help_requested else sys.stderr,
    )
    return 0 if help_requested else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
