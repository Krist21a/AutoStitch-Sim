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
from simulation.mounts import CONFIGS, INSTALLED, REFERENCE
from simulation.needle import geometry
from simulation.sources import CAM, ROOT, SCENE, sha, input_sha
from simulation.suture import LeftDriveBench, PadBench
from simulation.wound import endpoints
from teleoperation.suture import RunningSuture


def run(
    out,
    blind=False,
    speed=2,
    left_drive=False,
    mounting=REFERENCE,
    layout="original",
    pad="original",
    handoff=False,
    finish=None,
):
    out.mkdir(parents=True, exist_ok=False)
    source = {
        p.relative_to(ROOT).as_posix(): sha(p)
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
    b = (LeftDriveBench if left_drive else PadBench)(
        CONFIGS[mounting], layout=layout, pad=pad, finishing=handoff
    )
    ctrl = RunningSuture(b)
    rig = Rig(b)
    from simulation.flexpad import parameters

    setup = dict(
        simulated=True,
        finishing=handoff,
        driver="LR"[b.driver],
        mounting=b.mounting,
        layout=b.layout,
        pad=pad,
        flex=parameters() if pad != "original" else None,
        fixture=getattr(b, "fixture", None),
        ports_m=[a["scene_port_m"] for a in b.arm_specs.values()],
        dynamic_thread=b.thread is not None,
        sites=b.sites,
        fit_disk=ctrl.vision.fit_disk,
        scene=input_sha(SCENE),
        eyes=input_sha(CAM),
        baseline=input_sha("calibration/scene_reference.json"),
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
    surfaces = []
    start = time.monotonic()
    problem = "control cycle limit"
    try:
        with (out / "steps.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for i in range(80000):
                begin = time.perf_counter()
                prior = ctrl.phase
                msg = ctrl.update({70}, 0, speed)
                tick_ms = (time.perf_counter() - begin) * 1000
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
                    control_ms=tick_ms,
                    command_phase=prior,
                    q=b.observe().tolist(),
                    dq=ctrl.c.prev.tolist(),
                    msg=msg,
                    gap_mm=1000 * gap,
                    pair=pair,
                    rcm_mm=[1000 * actual(b, k)[1] for k in range(2)],
                    **ctrl.telemetry(),
                )
                if pad == "flex":
                    soft = b.pad.soft
                    surfaces.append(soft.delta.copy())
                    row["pad3d"] = dict(
                        peak_indent_mm=b.pad.peak * 1000,
                        indent_mm=b.pad.depression * 1000,
                        min_volume_ratio=float(soft.min_volume),
                        min_bank_gap_mm=float(soft.min_gap * 1000),
                        traction_n=b.pad.tip_force.tolist(),
                    )
                if b.thread is not None and (
                    i % 16 == 0 or ctrl.phase == "Done" or ctrl.fault
                ):
                    row["filament_m"] = b.line.tolist()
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
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
        raise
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
        if pad == "flex":
            np.savez_compressed(out / "surface.npz", delta=np.asarray(surfaces))
        np.save(out / "line.npy", b.line)
    ok = not problem and ctrl.completed == len(b.rows)
    if ok and handoff:
        from evaluation.handoff import snapshot

        if ctrl.phase != "Done" or np.any(ctrl.c.prev):
            raise ValueError("Unsettled handover")
        np.savez_compressed(out / "handoff.npz", **snapshot(b))
        if finish is not None:
            return finish(b, ctrl.c)
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--blind", action="store_true")
    p.add_argument("--speed", type=int, default=2, choices=(1, 2))
    p.add_argument("--left-drive", action="store_true")
    p.add_argument("--installed", action="store_true")
    p.add_argument("--layout", choices=("original", "upright"), default="original")
    p.add_argument("--pad", choices=("original", "matched", "flex"), default="original")
    p.add_argument("--handoff", action="store_true")
    args = p.parse_args()
    raise SystemExit(
        0
        if run(
            args.out,
            args.blind,
            args.speed,
            args.left_drive,
            INSTALLED if args.installed or args.layout == "upright" else REFERENCE,
            args.layout,
            args.pad,
            args.handoff,
        )
        else 1
    )
