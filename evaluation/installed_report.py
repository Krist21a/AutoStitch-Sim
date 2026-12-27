"""Compact evidence index. Keep trajectories, meshes and recordings outside Git."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from simulation.sources import sha


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def movie(path):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=nb_frames,width,height,duration",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    return dict(stream, sha256=sha(path))


def check_run(folder):
    meta = read(folder / "setup.json")
    a = read(folder / "audit.json")
    thread = read(folder / "thread.json")
    eye = read(folder / "handedness.json")
    clear = read(folder / "clearance.json")
    optical = read(folder.parent / ("optics-" + folder.name) / "sensitivity.json")
    if not (
        a["passed"]
        and eye["passed"]
        and optical["passed"]
        and thread["passed"]
        and clear["minimum_mm"] > 0
        and a["ticks"] == eye["frames"] == clear["ticks"] == thread["ticks"]
        and meta["dynamic_thread"]
        and meta["driver"] == eye["driver"] == a["driver"]
    ):
        raise ValueError("Missing independent acceptance checks")
    return dict(
        mounting=meta["mounting"],
        driver=meta["driver"],
        mujoco=meta["mujoco"],
        cycles=read(folder / "result.json")["cycles"],
        steps=a["ticks"],
        interrupted=a["interrupted_ticks"],
        exposures=a["exposures"],
        visual_perturbation=optical["passed"],
        max_rcm_mm=a["max_rcm_mm"],
        min_mechanical_gap_mm=a["min_gap_mm"],
        min_tool_mesh_vertical_mm=clear["minimum_mm"],
        peak_crossing_error_mm=max(max(r["planned_error_mm"]) for r in a["rows"]),
        peak_tail_error_mm=max(max(r["tail_error_mm"]) for r in a["rows"]),
        stereo={k: v for k, v in eye.items() if k != "segmentation"},
        segmented_views=len(eye["segmentation"]),
        thread=thread,
        sha256={
            name: sha(folder / name)
            for name in [
                "setup.json",
                "result.json",
                "steps.jsonl",
                "audit.json",
                "thread.json",
                "handedness.json",
                "clearance.json",
                "ownership.png",
                "review.html",
            ]
        },
        movie=movie(folder / "demo.mp4"),
    )


def check_tie(folder, runs):
    meta = read(folder / "setup.json")
    audit = read(folder / "audit.json")
    source = next(
        k
        for k, v in runs.items()
        if meta["s7_result_sha256"] == v["sha256"]["result.json"]
    )
    with np.load(folder / "state.npz") as data:
        if not np.array_equal(
            data["h"], read(folder.parent / source / "result.json")["tails"]
        ) or meta["state_sha256"] != sha(folder / "state.npz"):
            raise ValueError("S8 state not linked to the reported S7 channels")
    last = audit["events"][-1]
    return dict(
        source=source,
        parameters=meta["params"],
        steps=audit["steps"],
        complete=audit["completed"],
        fault=audit["fault"],
        released=audit["release_verified"],
        min_surface_mm=audit["min_saved_surface_gap_mm"],
        min_pair_mm=audit["min_substep_candidate_gap_mm"],
        peak_strain=audit["peak_local_abs_strain"],
        balance_error_m=audit["max_material_balance_error_m"],
        initial_mm=audit["events"][0]["gap_mm"],
        last=last,
        sha256=meta["state_sha256"],
    )


def collect(root):
    runs = {name: check_run(root / name) for name in ("right", "left")}
    experiments = {
        p.parent.name: check_tie(p.parent, runs)
        for p in sorted(root.glob("*/state.npz"))
    }
    return dict(
        simulated=True,
        stage="installed",
        scene_check=read(root / "scene.json")["status"],
        runs=runs,
        post_puncture=experiments,
        tie_recording=movie(root / "tie" / "demo.mp4"),
        combined=movie(root / "full.mp4"),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    report = collect(args.folder)
    args.report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
