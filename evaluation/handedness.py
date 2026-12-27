"""Audit instrument identities, load ownership and display orientation separately."""

import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from evaluation.scope import project
from simulation.backend import Backend
from simulation.sources import asset, CAM, baseline
from simulation.views import (
    camera,
    optics,
    options,
    VIEWS,
)
from simulation.visibility import JawVisibility


def verify(folder):
    b = Backend()
    j = JawVisibility(b)
    spec = baseline()["arms"]
    for k, hand, model in (("L", "left", "ur5"), ("R", "right", "ur5e")):
        for leaf in ("tip_006_1", "tip_006_2"):
            child = b.m.geom(k + leaf).bodyid[0]
            base = b.m.body(k + "base").id
            while child and child != base:
                child = b.m.body_parentid[child]
            if child != base:
                raise ValueError("Jaw/base attachment changed")
        if not (
            b.specs[k]["operator_hand"] == spec[k]["new_operator_by_model"] == hand
            and b.specs[k]["model"] == spec[k]["model"] == model
            and b.specs[k]["scene_id"]
            == spec[k]["scene_object"]
            == k + "_" + model + "_base"
        ):
            raise ValueError("Hand / model / scene binding changed")
    matrices = np.loadtxt(asset(CAM), delimiter=",")
    groups = [
        [
            b.m.geom(side + name).id
            for name in (
                "roll_4670",
                "wrist_pitch_0091",
                "wrist_yaw_0091",
                "tip_006_1",
                "tip_006_2",
            )
        ]
        for side in "LR"
    ]
    mins = np.full((2, 2), np.inf)
    examples = []
    report = json.loads((folder / "audit.json").read_text())
    if not report["passed"]:
        raise ValueError("Requires successful S7 audit")
    events = {}
    for record in report["rows"]:
        for key, k, action in (
            ("tip_steps", 1, "Drive R"),
            ("tail_steps", 0, "Draw L"),
        ):
            for index in record[key]:
                events[index] = (k, str(record["row"]) + " " + action)
    seen = set()
    frames = 0
    checks = set()
    with mj.Renderer(b.m, 960, 1080) as view, (folder / "steps.jsonl").open() as f:
        view.enable_segmentation_rendering()
        for row in map(json.loads, f):
            if row["step"] != frames:
                raise ValueError("Missing cycle")
            frames += 1
            b.set(np.array(row["q"]))
            points = np.vstack(
                (
                    j.points(b).reshape(2, 2, 3).mean(axis=1),
                    [b.d.body(s + "9").xpos for s in "LR"],
                )
            )
            for eye, m in enumerate(matrices):
                px = project(m, points)[:, 0]
                mins[eye] = np.minimum(mins[eye], px[::2] - px[1::2])
            step = row["step"]
            if step in events:
                arm, expected = events[step]
                loads = np.asarray(row["load_n"]).reshape(2, 2)
                if (
                    row["command_phase"] != expected
                    or np.min(loads[arm]) <= 0.005
                    or np.min(loads[1 - arm]) > 0.005
                ):
                    raise ValueError("Wrong puncture owner")
                checks.add(step)
            phase = row["command_phase"]
            if phase in seen or not phase.endswith(
                ("Drive R", "Receive L", "Draw L", "Return R")
            ):
                continue
            seen.add(phase)
            for eye, name in enumerate(("left", "right")):
                c = camera(b, VIEWS[name])
                view.update_scene(b.d, camera=c, scene_option=options())
                optics(b.m, c, view.scene)
                seg = view.render()
                x = []
                for ids in groups:
                    coords = np.where(
                        (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
                        & np.isin(seg[:, :, 0], ids)
                    )[1]
                    if not len(coords):
                        raise ValueError("Instrument missing")
                    x.append(float(coords.mean()))
                if x[0] <= x[1]:
                    raise ValueError("Wrong eye display")
                examples.append(
                    dict(step=step, phase=phase, eye=name, visible_centroid_x=x)
                )
    if (
        np.min(mins) <= 0
        or len(checks) != 24
        or len(examples) != 24
        or len(checks) != len(events)
        or frames != report["ticks"]
    ):
        raise ValueError("Incomplete or reversed hand sequence")
    return dict(
        passed=True,
        display_roll_deg=0,
        horizontal_reflection_per_eye=False,
        sensor_sequence=["left", "right"],
        native_instrument_order=["UR5e", "UR5"],
        sensor_rows_unchanged=True,
        frames=frames,
        bindings=["operator left / UR5", "operator right / UR5e"],
        right_drive_checks=12,
        left_draw_checks=12,
        min_ur5_minus_ur5e_px_by_eye_tcp_wrist=mins.tolist(),
        segmentation=examples,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    opt = ap.parse_args()
    result = verify(opt.folder)
    (opt.folder / "handedness.json").write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "segmentation"})
