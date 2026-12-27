"""Reconstruct joint ramps, braking bounds and fixed ports from an S7 log."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.run import actual
from evaluation.suture_setup import Setup
from simulation.backend import raw


def audit(folder):
    setup = Setup(folder)
    b = setup.robot()
    recording = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    q = np.asarray(recording["home"])
    v = np.zeros_like(q)
    dt = b.cfg["control_dt"]
    h = b.m.opt.timestep
    steps = round(dt / h)
    if steps < 1 or abs(h * steps - dt) > 1e-12:
        raise ValueError("Incompatible clock")
    ports = np.asarray(setup.ports)
    sites = [b.d.site(side + "port").xpos for side in "LR"]
    acceleration = np.asarray(b.cfg["acceleration"])
    offset = 1.6 * acceleration * dt
    physical = b.limits.copy()
    if setup.finishing:
        # Independent of the controller's copy. Retest the carriage guide
        # brake as well as each physical joint during paired continuations.
        physical[:, 6, 1] = np.minimum(physical[:, 6, 1], 0.154)
        if b.entry == 0:
            physical[:, 6, 0] = np.maximum(physical[:, 6, 0], 0.005)
    logical = physical.copy()
    logical[:, 10, :2] = [0, b.cfg["grip_max"]]
    peak_rcm = np.zeros(2)
    peak_ratio = 0.0
    min_gap = np.inf
    closest = ""
    count = 0

    def brake(distance):
        a = 2 * acceleration * np.maximum(0, distance)
        return 0.8 * (np.sqrt(offset**2 + a) - offset)

    with (folder / "steps.jsonl").open(encoding="utf-8") as stream:
        for i, row in enumerate(map(json.loads, stream)):
            if row["step"] != i or abs(row["sim_s"] - dt * (i + 1)) > 1e-7:
                raise ValueError(f"Missing control cycle {i}")
            command = np.asarray(row["dq"]).reshape(2, 11)
            delta = command - v
            change = np.maximum(abs(raw(delta)), abs(delta))
            if np.any(change > acceleration * dt + 1e-9):
                raise ValueError(f"Acceleration at cycle {i}")
            peak_ratio = max(peak_ratio, float(np.max(change / (acceleration * dt))))
            # Both the jaw motors and the logical yaw/grip are constrained.
            for x, u, limits in (
                (q, command, logical),
                (raw(q), raw(command), physical),
            ):
                low, high, speed = np.moveaxis(limits, -1, 0)
                if (
                    np.any(abs(u) > speed + 1e-9)
                    or np.any(-u > brake(x - low) + 1e-9)
                    or np.any(u > brake(high - x) + 1e-9)
                ):
                    raise ValueError(f"Speed or braking at cycle {i}")
            for j in range(1, steps + 1):
                q = q + h * (v + delta * (j / steps))
                if (
                    not b.valid(q)
                    or np.any(q[:, 6] < physical[:, 6, 0])
                    or np.any(q[:, 6] > physical[:, 6, 1])
                ):
                    raise ValueError(f"Joint range at {i}/{j}")
                b.set(q)
                if not np.array_equal(ports, sites):
                    raise ValueError(f"Moving port at {i}/{j}")
                rcm = 1000 * np.array([actual(b, k)[1] for k in (0, 1)])
                gap, pair = b.distance()
                if np.max(rcm) >= 0.1 or gap < b.cfg["margin_m"]:
                    raise ValueError(f"RCM or clearance at {i}/{j}")
                if gap < min_gap:
                    min_gap, closest = gap, pair
                peak_rcm = np.maximum(peak_rcm, rcm)
                count += 1
            if not np.allclose(q, row["q"], rtol=0, atol=1e-9):
                raise ValueError(f"Ramp integration mismatch at {i}")
            v = command
    if not count or row["phase"] != "Done" or np.any(v):
        raise ValueError("Incomplete motion or nonzero terminal velocity")
    return {
        "passed": True,
        "layout": setup.layout,
        "driver": setup.D,
        "ports_m": setup.ports,
        "substeps": count,
        "step_ms": h * 1000,
        "max_rcm_mm": peak_rcm.tolist(),
        "min_gap_mm": float(1000 * min_gap),
        "nearest_pair": closest,
        "peak_acceleration_ratio": peak_ratio,
        "terminal_velocity_zero": True,
        "carriage_bounds_mm": (1000 * physical[:, 6, :2]).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    payload = json.dumps(audit(args.folder), indent=2, allow_nan=False)
    (args.folder / "motion.json").write_text(
        payload + "\n", encoding="utf-8", newline="\n"
    )
    print(payload)
