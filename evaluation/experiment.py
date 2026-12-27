"""Run one offline experiment. Never use observer-only measurements as commands."""

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from evaluation.audit import audit
from evaluation.revision import revision
from evaluation.run import actual
from perception.frame import capture
from perception.render import Rig
from simulation.coupon import CouponBench
from simulation.sources import CAM, ROOT, SCENE, sha, input_sha
from simulation.transfer import TransferBench
from teleoperation.stitch import Mechanics, Stitch
from teleoperation.transfer import Transfer
from teleoperation.vision import VisualTransfer

STAGES = {c.stage: c for c in (Transfer, VisualTransfer, Mechanics, Stitch)}


def save(p, data):
    p.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def run(args):
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    sources = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for path in (
            "configs",
            "perception",
            "simulation",
            "teleoperation",
            "control",
            "evaluation",
            "kinematics",
        )
        for p in (ROOT / path).iterdir()
        if p.suffix in (".py", ".yaml")
    }
    save(
        out / "setup.json",
        dict(
            stage=args.stage,
            seed=args.seed,
            speed=args.speed,
            scenario=args.scenario,
            python=platform.python_version(),
            mujoco=mj.__version__,
            numpy=np.__version__,
            commit=revision(),
            inputs={
                name: input_sha(name)
                for name in (CAM, SCENE, "calibration/scene_reference.json")
            },
            source=sources,
            simulated=True,
        ),
    )
    rng = np.random.default_rng(args.seed)
    bench = (CouponBench if args.stage in ("s5", "s6") else TransferBench)()
    if args.scenario == "stiff":
        bench.pad.cfg["edge_stiffness"] *= 1.25
        bench.pad.cfg["foundation"] *= 1.25
    ctrl = STAGES[args.stage](bench)
    if args.scenario == "shift":
        for g in ctrl.plan:
            if g.name in ("Lift L", "Visual aim"):
                g.pose[0, :3, 3] += [0.0008, 0.0, 0.0006]
    rig = Rig(bench)
    readings = []
    rcm = []
    gaps = []
    phases = {}
    start = time.monotonic()
    loads = []
    fail = "tick budget"
    try:
        with (out / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for step in range(22000):
                prior = ctrl.phase
                msg = ctrl.update({70}, 0, args.speed)
                image = None
                if getattr(ctrl, "pending", False):
                    image = rig.pair()
                    if args.scenario == "occluded":
                        image[1][:] = 0
                    if args.scenario == "noise":
                        image = [
                            np.clip(
                                im.astype(float) + rng.normal(0, 5, im.shape), 0, 255
                            ).astype(np.uint8)
                            for im in image
                        ]
                    ctrl.receive(capture(ctrl, image))
                    # Optical measurement has already been consumed. Only the
                    # independent observer can now see the simulated marker.
                    truth = bench.d.geom("mark0").xpos.copy()
                    reading = dict(
                        step=step,
                        reason=ctrl.fault,
                        truth_mm=float(np.linalg.norm(ctrl.target - truth) * 1e3),
                    )
                    if ctrl.observations and not ctrl.fault:
                        ob = ctrl.observations[-1]
                        reading.update(ob)
                        if "tip" in ob:
                            reading["localization_mm"] = float(
                                np.linalg.norm(truth - ob["tip"]) * 1e3
                            )
                    readings.append(reading)
                rcm.append([actual(bench, k)[1] * 1e3 for k in (0, 1)])
                gap, pair = bench.distance()
                gaps.append(gap * 1000)
                loads.append(bench.needle.load.copy())
                event = ctrl.telemetry()
                row = dict(
                    step=step,
                    sim_s=bench.d.time,
                    command_phase=prior,
                    q=bench.observe().tolist(),
                    dq=ctrl.c.prev.tolist(),
                    rcm_mm=rcm[-1],
                    gap_mm=gaps[-1],
                    pair=pair,
                    msg=msg,
                    **event,
                )
                print(json.dumps(row, allow_nan=False), file=f)
                if (
                    step == 0
                    or prior != ctrl.phase
                    or image is not None
                    or msg
                    or ctrl.fault
                ):
                    if prior != ctrl.phase:
                        phases[prior] = step + 1
                    if image is None:
                        image = rig.pair()
                    Image.fromarray(np.hstack(image)).save(
                        out / f"{step:05}-{prior}.png"
                    )
                    print(step, prior, ctrl.phase, msg, ctrl.fault, flush=True)
                    f.flush()
                if ctrl.fault or msg or ctrl.phase == "Done":
                    fail = ctrl.fault or msg
                    break
    except Exception as exc:
        fail = f"{type(exc).__name__} {exc}"
        raise
    finally:
        rig.close()
        if rcm:
            contact = np.min(np.array(loads).reshape(-1, 2, 2), axis=2) > 0.005
            states = contact[:, 0].astype(int) + 2 * contact[:, 1]
            if not fail and not all((states == i).any() for i in [1, 2, 3]):
                fail = "Missing transfer contact evidence"
            if not fail and hasattr(bench, "pad") and not bench.pad.threaded.all():
                fail = "No retained crossing"
            if not fail and (min(gaps) < 1 or np.max(rcm) > 0.1):
                fail = "Independent geometry check"
            result = dict(
                stage=args.stage,
                scenario=args.scenario,
                seed=args.seed,
                speed=args.speed,
                complete=not fail and ctrl.phase == "Done",
                failure=fail,
                end=ctrl.phase,
                sim_s=bench.d.time,
                wall_s=time.monotonic() - start,
                ticks=len(gaps),
                min_gap_mm=min(gaps),
                max_rcm_mm=np.max(rcm, axis=0).tolist(),
                p95_rcm_mm=np.percentile(rcm, 95, axis=0).tolist(),
                peak_pad_n=np.max(loads, axis=0).tolist(),
                samples_by_contact=dict(
                    zip(
                        ("none", "L", "R", "LR"),
                        np.bincount(states, minlength=4).tolist(),
                    )
                ),
                completed_at_tick=phases,
                measurements=readings,
                final=ctrl.telemetry(),
            )
            if hasattr(bench, "pad"):
                result["sites_m"] = ctrl.sites.tolist()
                if np.isfinite(bench.pad.holes).all():
                    result["hole_errors_mm"] = (
                        np.linalg.norm(bench.pad.holes - ctrl.sites, axis=1) * 1000
                    ).tolist()
                np.savez_compressed(
                    out / "end.npz", thread=bench.pad.thread, films=bench.pad.y
                )
            save(out / "result.json", result)
    # Finish the raw trace first. An uninterrupted transfer cannot be
    # established from terminal states or aggregate contact counts.
    report = audit(out)
    save(out / "audit.json", report)
    print(
        "motion complete",
        result["complete"],
        "audit passed",
        report["passed"],
        "failures",
        report["failures"],
        flush=True,
    )
    return report["passed"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--speed", type=int, choices=(1, 2), default=2)
    p.add_argument("--seed", type=int, default=260909)
    p.add_argument(
        "--scenario",
        choices=["nominal", "noise", "occluded", "stiff", "shift"],
        default="nominal",
    )
    args = p.parse_args()
    if args.scenario in ("noise", "occluded") and args.stage not in ("s4", "s6"):
        p.error("Only S4/S6 have stereo feedback")
    if args.scenario in ("stiff", "shift") and args.stage not in ("s5", "s6"):
        p.error("Only S5/S6 have films")
    raise SystemExit(0 if run(args) else 1)
