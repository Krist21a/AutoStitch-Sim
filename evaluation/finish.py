"""Continuous S7 to S8 or a labelled offline paired study at an S7 boundary."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from control.servo import Servo
from evaluation.experiment import save
from evaluation.handoff import restore, snapshot
from evaluation.run import actual
from perception.render import Rig
from simulation import continuation
from simulation.mounts import INSTALLED
from simulation.sources import ROOT, sha


def winding(m, ctrl):
    """A complete TCP orbit is not evidence of a loop in the line."""
    from simulation.thread_contact import box_distance

    d = ctrl.d
    t = ctrl.fk()[d]
    p = m.thread.spans[-1][0]
    points = (p - t[:3, 3]) @ t[:3, :3]
    # Project only the moving strand near the finite mandrel. The gripper
    # itself, and all channel points, are excluded from the angular integral.
    rho = np.linalg.norm(points[:, :2], axis=1)
    mask = (
        (points[:, 2] >= -0.0102)
        & (points[:, 2] <= 0.0)
        & (rho < 0.012)
        & (rho > 0.00015)
    )
    theta = np.arctan2(points[:, 1], points[:, 0])
    step = np.diff(theta)
    turns = np.where(mask[1:] & mask[:-1], np.arctan2(np.sin(step), np.cos(step)), 0.0)
    gap = 1.0
    for frame in m.last[2 * d : 2 * d + 2]:
        x = (p - frame[0]) @ frame[1:].T
        for i in range(len(x) - 1):
            gap = min(gap, box_distance(x[i], x[i + 1], m.size)[2])
    from simulation.running_thread import RADIUS

    return {
        "tcp_rad": ctrl.angle,
        "line_rad": float(turns.sum()),
        "other_jaw_mm": (gap - RADIUS) * 1000,
    }


def measure(m):
    return {
        "min_volume_ratio": float(m.soft.min_volume),
        "minimum_wall_mm": 1000 * float(m.soft.min_gap),
        "widths_mm": (1000 * m.gap()).tolist(),
        "internal_mN": (1000 * m.internal).tolist(),
        "external_mN": m.external * 1000,
        "channel_rest_mm": (1000 * m.natural).tolist(),
        "spans_mm": [length * 1000 for _, _, length in m.thread.spans],
        "reserve_mm": m.reserve * 1000,
        "drift_um": 1e6 * abs(m.rest.sum() + m.natural.sum() - m.budget),
        "eps": float(m.thread.stats[8]),
        "contact_gap_mm": (
            1000 * np.minimum(0.00005, np.r_[m.thread.stats[4:8], m.jaw_gap])
        ).tolist(),
        "tactile_mN": (m.tactile * 1000).tolist(),
        "docked": m.docked,
    }


def trial(b, servo, out, source, load, settings, mode):
    from teleoperation.finish import Finish

    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    before = snapshot(b)
    if np.any(servo.prev):
        raise ValueError("Moving handover")
    from simulation.tie import from_running

    m = from_running(b, settings)
    after = snapshot(b)
    if any(not np.array_equal(before[k], after[k]) for k in before):
        raise ValueError("Discontinuous handoff")
    meta = json.loads((source / "setup.json").read_text(encoding="utf-8"))
    meta.update(
        home=b.observe().tolist(),
        start_s=b.d.time,
        mode=mode,
        load_mN=load,
        params=m.cfg,
        handoff_sha=sha(source / "handoff.npz"),
        same_state=True,
        source_s8={
            name: sha(ROOT / name)
            for name in (
                "simulation/bulk.py",
                "simulation/flexpad.py",
                "configs/finish.yaml",
                "simulation/thread_contact.py",
                "simulation/suture_contact.py",
                "simulation/continuation.py",
                "teleoperation/finish.py",
                "teleoperation/suture.py",
                "perception/strand.py",
                "evaluation/finish.py",
            )
        },
    )
    save(out / "setup.json", meta)
    rig = Rig(b)
    try:
        images = rig.pair()
    finally:
        rig.close()
    Image.fromarray(np.hstack(images)).save(out / "grasp.png")
    summary = {
        "mode": mode,
        "load_mN": load,
        "initial_mm": (m.gap() * 1000).tolist(),
        "fault": "cycle limit",
        "phase": "Acquire",
        "reached_release": False,
    }
    t0 = b.d.time
    high = 0.0
    mind = np.full(5, 1.0)
    err = 0.0
    min_gap = 1.0
    phases = {}
    surfaces = []
    last = {}
    try:
        ctrl = Finish(b, servo, m, images)
        summary.update(visible_eyes=ctrl.views, estimated_m=ctrl.sites.tolist())
        with (out / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for i in range(10000):
                phase = ctrl.phase
                summary["phase"] = phase
                if phase == "Relax":
                    t = b.d.time - ctrl.release_time
                    m.external = (
                        load
                        * 0.001
                        * max(0.0, min(1.0, (t - 1.2) / 0.4, (3.2 - t) / 0.4))
                    )
                fault = ctrl.update({70})
                last = measure(m)
                if phase in ("Wind", "Oppose"):
                    last.update(winding(m, ctrl))
                surfaces.append(m.soft.delta.copy())
                gap, pair = b.distance()
                rcm = [1000 * actual(b, k)[1] for k in range(2)]
                row = dict(
                    step=i,
                    phase=ctrl.phase,
                    command_phase=phase,
                    sim_s=b.d.time - t0,
                    q=b.observe().tolist(),
                    dq=servo.prev.tolist(),
                    rcm_mm=rcm,
                    robot_gap_mm=1000 * gap,
                    nearest=pair,
                    fault=fault,
                    **last,
                )
                if not i % 20 or ctrl.phase != phase or fault:
                    row["line_m"] = b.line.tolist()
                print(json.dumps(row, allow_nan=False), file=f)
                high = max(high, last["eps"])
                mind = np.minimum(mind, last["contact_gap_mm"])
                min_gap = min(min_gap, gap)
                err = max(err, *rcm)
                if not i % 400 or ctrl.phase != phase or fault:
                    f.flush()
                    print(
                        out.name,
                        i,
                        phase,
                        "->",
                        ctrl.phase,
                        np.round(last["widths_mm"], 3),
                        round(high, 5),
                        fault,
                        flush=True,
                    )
                if ctrl.phase != phase:
                    phases[phase] = last
                if phase == "Relax" and 2.39 < t <= 2.40:
                    summary["loaded"] = last
                if ctrl.phase == "Relax":
                    summary["reached_release"] = True
                if fault or ctrl.phase == "Done":
                    summary.update(fault=fault, phase=ctrl.phase)
                    break
    except Exception as e:
        summary["fault"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        summary["grip_slip"] = "Filament slipped" in summary["fault"]
        summary["winding_requested"] = settings.get("wrap", True)
        summary["completed_motion"] = (
            summary["phase"] == "Done" and not summary["fault"]
        )
        summary["min_volume_ratio"] = float(m.soft.min_volume)
        summary["minimum_wall_mm"] = float(1000 * m.soft.min_gap)
        summary.update(
            last=last,
            phases=phases,
            peak_strain=high,
            minimum_mm=mind.tolist(),
            peak_rcm_mm=err,
            min_robot_mm=min_gap * 1000,
            step_count=m.ticks,
            peak_bilateral_mN=(1000 * m.peaks).tolist(),
            sim_s=b.d.time - t0,
            wall_s=time.perf_counter() - start,
        )
        save(out / "result.json", summary)
        np.savez_compressed(out / "surface.npz", delta=np.asarray(surfaces))
    return not summary["fault"] and summary["phase"] == "Done"


def run(args):
    params = continuation.parameters()
    params["wrap"] = not args.pull_only
    if args.tip_orbit:
        params.pop("orbit", None)
    elif args.oppose_m is not None:
        if not 0 < args.oppose_m <= 0.022:
            raise ValueError("Expected a positive stroke up to 22 mm")
        params["orbit"]["oppose_m"] = args.oppose_m
    params["distributed"] = args.distributed
    if args.log_compression is not None:
        params["log_compression"] = args.log_compression
    for key in ("ea_n", "ei_nm2", "lining_mu", "self_mu", "dt_s", "channel_drag_n"):
        value = getattr(args, key)
        if value is not None:
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Expected a positive finite material parameter")
            params[key] = value
    if args.from_s7:
        b = restore(args.from_s7)
        return trial(
            b, Servo(b), args.out, args.from_s7, args.load_mn, params, "paired"
        )
    from evaluation import suture

    def finish(b, servo):
        return trial(
            b,
            servo,
            args.out / "finish",
            args.out,
            args.load_mn,
            params,
            "uninterrupted",
        )

    return suture.run(
        args.out,
        mounting=INSTALLED,
        layout="upright",
        pad="flex",
        handoff=True,
        finish=finish,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--from-s7", type=Path)
    p.add_argument(
        "--oppose-m", type=float, help="Encoder travel limit for the opposing pull"
    )
    p.add_argument(
        "--tip-orbit",
        action="store_true",
        help="Negative control with an orbit beyond the distal tip",
    )
    p.add_argument(
        "--distributed",
        action="store_true",
        help="A separate test with the same resultant spread over the bank surface",
    )
    p.add_argument(
        "--pull-only",
        action="store_true",
        help="Ablation: omit winding, open both instruments after traction",
    )
    p.add_argument("--load-mn", type=float, choices=(0.0, 4.0), default=0.0)
    for opt in ("ea-n", "ei-nm2", "lining-mu", "self-mu", "dt-s", "channel-drag-n"):
        p.add_argument("--" + opt, type=float)
    p.add_argument(
        "--log-compression",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compare the finite-compression bulk energy under the same point load",
    )
    raise SystemExit(0 if run(p.parse_args()) else 1)
