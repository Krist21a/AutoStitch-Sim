"""Paired pad benchmarks. All inputs are post-hoc, never control inputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from simulation.sources import sha


def read(folder, label):
    return json.loads((folder / f"{label}.json").read_text(encoding="utf-8"))


def needle(folder):
    setup = read(folder, "setup")
    a, t = read(folder, "audit"), read(folder, "thread")
    if not a["passed"] or not t["passed"] or a["ticks"] != t["ticks"]:
        raise ValueError(f"Unverified three-stitch run {folder}")
    trace, timing = [], []
    with (folder / "steps.jsonl").open(encoding="utf-8") as log:
        for row in map(json.loads, log):
            frame = row.get("pad3d", {})
            trace.append(
                [row["sim_s"], frame.get("indent_mm", 0.0), row["material"]["depth_mm"]]
            )
            timing.append(row["control_ms"])
    trace = np.asarray(trace)
    if len(trace) != a["ticks"]:
        raise ValueError("Incomplete trajectory")
    response = []
    for segment in a["rows"]:
        start, end = segment["tip_steps"][0], segment["tip_steps"][-1]
        peak = int(start + np.argmax(trace[start : end + 1, 1]))
        after = end + 100
        response.append(
            {
                "stitch": segment["row"],
                "peak_s": trace[peak, 0],
                "peak_indentation_mm": trace[peak, 1],
                "one_second_after_exit_mm": trace[after, 1],
                "tip_depth_mm": float(trace[start : end + 1, 2].max()),
            }
        )
    summary = {
        "folder": folder.name,
        "pad": setup["pad"],
        "sim_s": a["sim_s"],
        "interrupted": a["interrupted_ticks"],
        "controlled_update_ms_median_p95": np.percentile(timing, [50, 95]).tolist(),
        "min_thread_substep_mm": min(t["substep_min_mm_capped_at_0_05"]),
        "max_indentation_mm": float(trace[:, 1].max()),
        "response": response,
        "peak_local_abs_strain": t["peak_strain"],
        "min_volume_ratio": a.get("min_volume_ratio"),
    }
    if setup["pad"] == "flex":
        motion = read(folder, "motion")
        if not motion["passed"] or read(folder, "clearance")["minimum_mm"] <= 0:
            raise ValueError("Mechanical audit failed")
        summary.update(
            max_rcm_mm=max(motion["max_rcm_mm"]), min_mechanical_mm=motion["min_gap_mm"]
        )
    return summary, trace


def closure(folder):
    setup = read(folder, "setup")
    a = read(folder, "audit")
    if not a["passed"] or sha(folder / "state.npz") != setup["state_sha256"]:
        raise ValueError(f"Unverified contact record {folder}")
    with np.load(folder / "state.npz") as data:
        gaps = data["gap"] * 1000
        t = data["ticks"] * setup["dt_s"]
        start = int(np.argmin(abs(t - 3.6)))
        if not np.isclose(t[start], 3.6):
            raise ValueError("Missing end of initial pull")
    return {
        "folder": folder.name,
        "initial_mm": gaps[0].tolist(),
        "pull_mm": gaps[start].tolist(),
        "closure_mm": (gaps[0] - gaps[start]).tolist(),
        "released_final_mm": gaps[-1].tolist(),
        "min_width_mm": gaps.min(axis=0).tolist(),
        "min_self_substep_mm": a["min_substep_candidate_gap_mm"],
        "min_skin_substep_mm": a.get("min_substep_skin_gap_mm"),
        "min_saved_surface_mm": a["min_saved_surface_gap_mm"],
        "peak_local_abs_strain": a["peak_local_abs_strain"],
        "min_volume_ratio": a.get("min_volume_ratio"),
        "physics_ms_per_30_simulated_ms_median_p95": a["physics_ms_median_p95"],
    }, np.column_stack([t, gaps])


def plot(output, runs):
    # No smoothing or synthetic samples. All three traces are measured widths.
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1170" height="730">',
        '<rect width="100%" height="100%" fill="#f6f8fb"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#163249">',
    ]

    def label(x, y, text, size=16):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{text}</text>')

    label(48, 49, "三针拉紧后，切口还会回张多少？", 27)
    label(
        48,
        86,
        "使用相同的 12 个过孔和送线参数。横轴为仿真秒，纵轴为三个材料标记处的间距（mm）。",
    )
    colors = ("#05665c", "#bb5b0e", "#5861a5")
    for i, c in enumerate(colors):
        x = 76 + 124 * i
        parts.append(f'<path d="M{x},123 h27" stroke="{c}" stroke-width="4"/>')
        label(x + 35, 129, f"第{i + 1}针")
    for k, (title, data) in enumerate(runs):
        y = 188 + k * 268
        label(48, y - 14, title, 20)
        for w in range(0, 11, 2):
            yy = y + 190 - 19 * w
            label(48, yy + 5, str(w), 14)
            parts.append(f'<path d="M80,{yy} h1030" stroke="#ccd8dd"/>')
        for t in (0, 3.6, 9.3, 15.3, 17.7):
            x = 80 + t * 1030 / data[-1, 0]
            label(x - 10, y + 214, f"{t:g}", 14)
            if 0 < t < 17.7:
                parts.append(
                    f'<path d="M{x},{y} v190" stroke="#879ca8" stroke-dasharray="4 4"/>'
                )
        for i, c in enumerate(colors):
            points = " ".join(
                f"{80 + t * 1030 / data[-1, 0]:.2f},{y + 190 - 19 * v:.3f}"
                for t, v in data[:, [0, i + 1]]
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{c}" stroke-width="2"/>'
            )
    label(
        50,
        711,
        "3.6 秒完成初拉，15.3 秒松手。两次试验均使用理想送线夹，未测试双臂打结。",
        15,
    )
    (output / "closure.svg").write_text(
        "\n".join(parts + ["</g></svg>\n"]), encoding="utf-8", newline="\n"
    )


def compare(output, rigid, matched, flex, reduced, volume):
    x, y, z = [read(p, "setup") for p in (rigid, matched, flex)]
    for key in (
        "layout",
        "driver",
        "home",
        "speed",
        "origins",
        "ports_m",
        "eyes",
        "scene",
        "fixture",
    ):
        if x[key] != y[key] or y[key] != z[key]:
            raise ValueError("Unpaired S7 settings: " + key)
    if [p["pad"] for p in (x, y, z)] != ["original", "matched", "flex"] or y[
        "flex"
    ] != z["flex"]:
        raise ValueError("Unpaired cutting law")
    first, second = [read(p, "setup") for p in (reduced, volume)]
    for key in ("params", "dt_s", "stride", "scene_sha256", "s7_result_sha256"):
        if first[key] != second[key]:
            raise ValueError("Unpaired S8 settings: " + key)
    with np.load(reduced / "state.npz") as a, np.load(volume / "state.npz") as b:
        if not np.array_equal(a["h"], b["h"]) or not np.array_equal(
            a["ticks"], b["ticks"]
        ):
            raise ValueError("Different portals or sampling times")
    trials = [needle(p)[0] for p in (rigid, matched, flex)]
    old, u = closure(reduced)
    new, v = closure(volume)
    output.mkdir(parents=True, exist_ok=False)
    (output / "paired.json").write_text(
        json.dumps({"needle": trials, "closure": [old, new]}, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    plot(output, [("原 21 截面模型", u), ("三维四面体模型", v)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("output", "rigid", "matched", "flex", "reduced", "volume"):
        p.add_argument(arg, type=Path)
    compare(**vars(p.parse_args()))
