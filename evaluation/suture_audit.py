"""Post-hoc tests of the actual free body, contacts, and final line."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from evaluation.suture_setup import Setup
from perception.stereo import Stereo
from simulation.backend import raw
from simulation.needle import geometry
from simulation.pad_plan import START
from simulation.sources import CAM, SCENE, baseline, camera_rows, input_sha
from simulation.wound import height, rows


def crossings(p, levels=None):
    depth = (height(p[:, :2]) if levels is None else levels) - p[:, 2]
    steps = np.flatnonzero(np.diff((depth > 0).astype(np.int8)))
    t = depth[steps] / (depth[steps] - depth[steps + 1])
    xyz = p[steps] + t[:, None] * (p[steps + 1] - p[steps])
    return steps + 1, xyz


def nominal(o, entry=1):
    # Sample the nominal needle circle independently of the controller.
    theta = np.linspace(0, np.pi, 4097)
    radius = np.linalg.norm(geometry()[2][0])
    path = o + radius * np.column_stack(
        ((1 if entry else -1) * np.cos(theta), np.zeros_like(theta), -np.sin(theta))
    )
    _, xyz = crossings(path)
    if len(xyz) != 4:
        raise ValueError("Nominal path must intersect both wound lips")
    return xyz


def runs(held):
    return [(int(v), sum(1 for _ in group)) for v, group in groupby(held)]


def audit(folder):
    log = list(map(json.loads, (folder / "steps.jsonl").open(encoding="utf-8")))
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    obs = json.loads((folder / "observations.json").read_text(encoding="utf-8"))
    line = np.load(folder / "line.npy")
    errors = []
    cfg = Setup(folder)
    sign = 1 if cfg.entry else -1
    d, r = cfg.driver, cfg.receiver

    def check(test, label):
        if not test:
            errors.append(label)

    def values(label):
        return np.asarray([step[label] for step in log])

    check(
        setup["simulated"]
        and setup["scene"] == input_sha(SCENE)
        and setup["eyes"] == input_sha(CAM)
        and setup["baseline"] == input_sha("calibration/scene_reference.json"),
        "scene",
    )
    origins = rows()
    n = len(origins)
    check(
        result["cycles"] == n and result["phase"] == log[-1]["phase"] == "Done",
        "incomplete",
    )
    check(
        not result["fault"] and not any(r["msg"] or r["fault"] for r in log),
        "controller stop",
    )
    check(
        np.array_equal(values("step"), np.arange(len(log)))
        and np.allclose(
            values("sim_s"), np.arange(1, len(log) + 1) * 0.01, rtol=0, atol=1.0e-7
        ),
        "missing cycles",
    )
    check(
        np.max(values("rcm_mm")) < 0.1 and np.min(values("gap_mm")) >= 1.0,
        "fixed ports / mechanical clearance",
    )
    q = values("q")
    dq = values("dq").reshape(-1, 2, 11)
    check(
        np.allclose(q[0], setup["home"])
        and np.allclose(
            np.diff(q, axis=0),
            0.01 * (0.4 * dq[:-1] + 0.6 * dq[1:]),
            atol=1.0e-9,
            rtol=0,
        ),
        "command integration",
    )
    limits = np.asarray(
        [a["scene_jaw_joint_limits_min_max_speed"] for a in baseline()["arms"].values()]
    )
    check(
        np.all(raw(q) >= limits[:, :, 0] - 1.0e-9)
        and np.all(raw(q) <= limits[:, :, 1] + 1.0e-9)
        and np.all((q[:, :, 10] >= 0) & (q[:, :, 10] <= 0.6))
        and np.all(np.abs(raw(dq)) <= limits[:, :, 2] + 1.0e-9),
        "joint range / speed",
    )
    check(np.all(dq[-1] == 0), "moving at finish")
    load = values("load_n").reshape(-1, 2, 2)
    held = np.min(load, axis=2) > 0.005
    sequence = runs(held[:, 0].astype(int) + 2 * held[:, 1])
    check(
        [a for a, _ in sequence] == [1 << d] + [3, 1 << r, 3, 1 << d] * n
        and all(b >= 10 for a, b in sequence if a == 3),
        "continuous driver/both/receiver/both/driver",
    )
    check(not any(x["support"] for x in log), "unexpected support")
    p = values("wire")
    check(np.max(np.abs(np.linalg.norm(p[:, 3:], axis=1) - 1)) < 1.0e-8, "quaternion")
    rot = Rotation.from_quat(p[:, [4, 5, 6, 3]])
    tip, tail = [p[:, :3] + rot.apply(m) for m in geometry()[2][[0, -1]]]
    check(
        max(np.max(np.linalg.norm(np.diff(x, axis=0), axis=1)) for x in (tip, tail))
        < 0.0005,
        "discontinuous needle",
    )
    from evaluation.flex_audit import RecordedSurface

    skin = RecordedSurface(folder)
    tip_z = skin.levels(tip)
    ti, holes = crossings(tip, tip_z)
    ei, end = crossings(tail, skin.levels(tail))
    if skin.pad is not None:
        depth_mm = [s["material"]["depth_mm"] for s in log]
        check(
            np.allclose((tip_z - tip[:, 2]) * 1000, depth_mm, atol=1e-7, rtol=0),
            "deformed tip depth",
        )
        check(
            all(
                s["pad3d"]["min_volume_ratio"] > 0 and s["pad3d"]["min_bank_gap_mm"] > 0
                for s in log
            ),
            "inverted pad or crossed incision",
        )
        check(
            len(holes) == len(result["tips"])
            and len(end) == len(result["tails"])
            and np.allclose(holes, result["tips"], atol=1e-9, rtol=0)
            and np.allclose(end, result["tails"], atol=1e-9, rtol=0),
            "recorded crossing mismatch",
        )
    check(len(ti) == len(ei) == 4 * n, "crossing count")
    summaries = []
    camera = Stereo(
        camera_rows(),
        geometry()[2],
        fit_disk=setup.get("fit_disk", False),
    )
    localization = []
    for j, m in enumerate(obs):
        if m.get("fault"):
            check(False, "optical veto " + m["phase"])
            continue
        check(
            m["sequence"] == j
            and m["phase"] == log[m["step"]]["command_phase"]
            and not dq[m["step"]].any(),
            "frame sequence / stationarity",
        )
        rgb = np.asarray(Image.open(folder / f"{m['step']:05}-stereo.png"))
        fit = camera.observe(np.split(rgb, 2, axis=1))
        estimate = np.asarray(m["pose"])
        estimated_tip = estimate[:3, :3] @ geometry()[2][0] + estimate[:3, 3]
        measured = tip[m["step"]]
        localization.append(
            {
                "step": m["step"],
                "fused_tip_mm": float(1000 * np.linalg.norm(estimated_tip - measured)),
                "rgb_tip_mm": float(1000 * np.linalg.norm(fit.xyz[0] - measured)),
                "reprojection_px": float(fit.rms),
            }
        )
        check(
            np.array_equal(fit.used, m["markers"])
            and abs(fit.rms - m["rms_px"]) < 1.0e-6,
            "RGB replay",
        )
    for i, o in enumerate(origins):
        label = str(i + 1)
        aim = [
            x
            for x in obs
            if x["phase"] == label + " Aim " + cfg.D and not x.get("fault")
        ]
        ret = [
            x for x in obs if x["phase"] == label + " Aim return" and not x.get("fault")
        ]
        check(
            len(aim) >= 2
            and bool(ret)
            and aim[0]["residual_mm"] >= 0.3
            and aim[-1]["residual_mm"] < 0.3
            and ret[-1]["residual_mm"] < 0.3,
            label + " missing visual correction",
        )
        section = slice(4 * i, 4 * i + 4)
        pts = holes[section]
        tail_pts = end[section]
        if len(pts) != 4 or len(tail_pts) != 4 or not aim or not ret:
            continue
        check(
            all(
                log[j]["command_phase"] == label + " Drive " + cfg.D
                and held[j, d]
                and not held[j, r]
                for j in ti[section]
            )
            and all(
                log[j]["command_phase"] == label + " Draw " + cfg.R
                and held[j, r]
                and not held[j, d]
                for j in ei[section]
            ),
            label + " wrong owner",
        )
        check(
            ti[section][-1] < ei[section][0]
            and np.all(np.diff(pts[:, 0]) * sign < 0)
            and sign * pts[1, 0] > sign * o[0] > sign * pts[2, 0],
            label + " skipped lip",
        )
        drift = np.linalg.norm(pts - nominal(o, cfg.entry), axis=1) * 1000
        miss = np.linalg.norm(tail_pts - pts, axis=1) * 1000
        check(np.max(drift) <= 1.0 and np.max(miss) <= 1.0, label + " channel error")
        matched = np.argmin(
            np.linalg.norm(line[None, :, :] - tail_pts[:, None, :], axis=2), axis=1
        )
        check(
            np.all(np.diff(matched) > 0)
            and np.max(np.linalg.norm(line[matched] - tail_pts, axis=1)) < 1.0e-6,
            label + " thread not retained",
        )
        initial = o + Rotation.from_euler("y", sign * START).apply(
            [sign * np.linalg.norm(geometry()[2][0]), 0, 0]
        )
        before_after = [
            1000 * float(np.linalg.norm(tip[x["step"]] - initial))
            for x in (aim[0], aim[-1])
        ]
        check(before_after[1] < before_after[0], label + " failed to reduce tip error")
        summaries.append(
            dict(
                row=i + 1,
                aim_mm=[x["residual_mm"] for x in aim],
                return_mm=[x["residual_mm"] for x in ret],
                tip_before_after_mm=before_after,
                tip_steps=ti[section].tolist(),
                tail_steps=ei[section].tolist(),
                planned_error_mm=drift.tolist(),
                tail_error_mm=miss.tolist(),
            )
        )
    check(
        len(line) > 1
        and np.isfinite(line).all()
        and np.linalg.norm(line[-1] - tail[-1]) < 1.0e-8,
        "line detached",
    )
    return dict(
        passed=not errors,
        mounting=cfg.mounting,
        pad=cfg.pad,
        peak_indent_mm=float(max(0, -1000 * skin.deltas[:, :, :, 2].min()))
        if skin.pad
        else 0.0,
        min_volume_ratio=log[-1].get("pad3d", {}).get("min_volume_ratio"),
        layout=cfg.layout,
        ports_m=cfg.ports,
        driver=cfg.D,
        receiver=cfg.R,
        native_order=cfg.native,
        errors=errors,
        ticks=len(log),
        sim_s=log[-1]["sim_s"],
        exposures=len(obs),
        transitions=sequence,
        interrupted_ticks=int(np.sum(~held.any(axis=1))),
        optical_errors=localization,
        max_rcm_mm=values("rcm_mm").max(axis=0).tolist(),
        min_gap_mm=float(values("gap_mm").min()),
        peak_pad_N=load.max(axis=0).tolist(),
        rows=summaries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    data = audit(args.folder)
    payload = json.dumps(data, indent=2, allow_nan=False)
    (args.folder / "audit.json").write_text(
        payload + "\n", encoding="utf-8", newline="\n"
    )
    print(payload)
    raise SystemExit(int(not data["passed"]))
