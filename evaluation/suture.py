"""Uninterrupted S7 run with observation-only audit data. No device I/O."""

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from evaluation.experiment import save
from evaluation.run import actual
from perception.frame import capture
from perception.render import Rig
from simulation.needle import geometry
from simulation.sources import CAM, ROOT, SCENE, asset, sha
from simulation.suture import PadBench
from simulation.wound import endpoints
from teleoperation.suture import RunningSuture


def run(out, blind=False, speed=2):
    out.mkdir(parents=True, exist_ok=False)
    source = {
        str(p.relative_to(ROOT)): sha(p)
        for path in (
            "configs",
            "control",
            "perception",
            "simulation",
            "teleoperation",
            "kinematics",
            "evaluation",
        )
        for p in (ROOT / path).iterdir()
        if p.suffix in (".py", ".yaml")
    }
    b = PadBench()
    ctrl = RunningSuture(b)
    rig = Rig(b)
    setup = dict(
        simulated=True,
        fit_disk=ctrl.vision.fit_disk,
        scene=sha(asset(SCENE)),
        eyes=sha(asset(CAM)),
        baseline=sha(asset("calibration/scene_reference.json")),
        source=source,
        mujoco=mujoco.__version__,
        speed=speed,
        blind=blind,
        origins=b.rows.tolist(),
        home=b.home.tolist(),
        preload=b.experiment["preload"].tolist(),
    )
    save(out / "setup.json", setup)
    obs = []
    start = time.monotonic()
    problem = "control cycle limit"
    try:
        with (out / "steps.jsonl").open("x") as f:
            for i in range(80000):
                prior = ctrl.phase
                msg = ctrl.update({70}, 0, speed)
                if ctrl.pending:
                    pair = rig.pair()
                    if blind:
                        pair[1][:] = 0
                    _, w = ctrl.shots[ctrl.index]
                    n = len(ctrl.observations)
                    ctrl.receive(capture(ctrl, pair))
                    Image.fromarray(np.hstack(pair)).save(out / f"{i:05}-stereo.png")
                    # The independent observer sees the true needle only after
                    # the RGB measurement has been consumed.
                    p = endpoints(b.needle.pose)
                    a = geometry()[2][[0, -1]]
                    truth = 1000 * np.linalg.norm(
                        p - a @ w[:3, :3].T - w[:3, 3], axis=1
                    )
                    m = dict(
                        step=i, phase=prior, fault=ctrl.fault, error_mm=truth.tolist()
                    )
                    if len(ctrl.observations) > n:
                        m.update(ctrl.observations[-1])
                    obs.append(m)
                    save(out / "observations.json", obs)
                    print(
                        "RGB",
                        i,
                        prior,
                        m.get("residual_mm"),
                        truth,
                        ctrl.fault,
                        flush=True,
                    )
                gap, pair = b.distance()
                row = dict(
                    step=i,
                    sim_s=b.d.time,
                    command_phase=prior,
                    q=b.observe().tolist(),
                    dq=ctrl.c.prev.tolist(),
                    msg=msg,
                    gap_mm=1000 * gap,
                    pair=pair,
                    rcm_mm=[1000 * actual(b, k)[1] for k in range(2)],
                    **ctrl.telemetry(),
                )
                print(json.dumps(row, allow_nan=False), file=f)
                if prior != ctrl.phase or i % 1000 == 0 or msg or ctrl.fault:
                    f.flush()
                    print(
                        i,
                        round(time.monotonic() - start, 2),
                        prior,
                        "->",
                        ctrl.phase,
                        b.needle.load.round(4),
                        len(b.pad.tip),
                        len(b.pad.tail),
                        msg,
                        ctrl.fault,
                        flush=True,
                    )
                if msg or ctrl.fault or ctrl.phase == "Done":
                    problem = ctrl.fault or msg
                    break
    finally:
        rig.close()
        save(
            out / "result.json",
            dict(
                sim_s=b.d.time,
                wall_s=time.monotonic() - start,
                fault=problem,
                phase=ctrl.phase,
                cycles=ctrl.completed,
                corrections=ctrl.corrections,
                tips=np.array(b.pad.tip).tolist(),
                tails=np.array(b.pad.tail).tolist(),
                max_depth_mm=float(b.pad.max_depth * 1000),
                frames=len(obs),
            ),
        )
        np.save(out / "line.npy", b.line)
    return not problem and ctrl.completed == len(b.rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--speed", type=int, default=2, choices=(1, 2))
    args = p.parse_args()
    raise SystemExit(0 if run(args.out, args.blind, args.speed) else 1)
