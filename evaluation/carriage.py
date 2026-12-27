"""Slide travel and braking during a continuous bench recording, including failed trials."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.experiment import save


def verify(home, positions, commands, acceleration, dt, h, lower=0.005):
    if not len(commands):
        return {"passed": False, "cycles": 0}
    steps = round(dt / h)
    if steps <= 0 or abs(h * steps - dt) > 1e-12:
        raise ValueError("Incompatible joint clock")
    x = np.vstack((home, positions[:-1]))
    v = np.vstack((np.zeros(2), commands[:-1]))
    offset = 1.6 * acceleration * dt

    def brake(remain):
        return 0.8 * (
            np.sqrt(offset**2 + 2 * acceleration * np.maximum(0.0, remain)) - offset
        )

    excess = np.maximum(-commands - brake(x - lower), commands - brake(0.154 - x))
    low = high = x
    for j in range(1, steps + 1):
        x = x + h * (v + (commands - v) * (j / steps))
        low = np.minimum(low, x)
        high = np.maximum(high, x)
    mismatch = float(np.max(abs(x - positions)))
    unsafe = (low < lower) | (high > 0.154) | (excess > 1e-9)
    indices = np.flatnonzero(unsafe.any(axis=1))
    return {
        "passed": bool(not len(indices) and mismatch <= 1e-9),
        "cycles": len(commands),
        "substeps": len(commands) * steps,
        "first_invalid_cycle": int(indices[0]) if len(indices) else None,
        "failed_cycles": len(indices),
        "min_mm": float(low.min() * 1e3),
        "max_mm": float(high.max() * 1e3),
        "peak_braking_excess_mm_s": max(0.0, float(excess.max() * 1e3)),
        "max_ramp_difference_mm": mismatch * 1e3,
    }


def audit(folder, bench):
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    if not setup.get("finishing"):
        raise ValueError("Expected a continuous bench trial")
    home = np.array(setup["home"])[:, 6]
    position = []
    command = []
    stopped = None
    with (folder / "steps.jsonl").open(encoding="utf-8") as stream:
        for i, row in enumerate(map(json.loads, stream)):
            if row["step"] != i:
                raise ValueError("Non-contiguous motion")
            if row["fault"]:
                stopped = row["fault"]
                break
            position.append([q[6] for q in row["q"]])
            command.append(np.asarray(row["dq"]).reshape(2, 11)[:, 6])
    answer = verify(
        home,
        np.asarray(position),
        np.asarray(command),
        bench.cfg["acceleration"][6],
        bench.cfg["control_dt"],
        bench.m.opt.timestep,
        0.005 if bench.entry == 0 else 0.0,
    )
    answer["stopped_before_cycle"] = stopped
    return answer


def main():
    from evaluation.suture_setup import Setup

    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = {}
    cache = {}
    for path in args.folders:
        setup = Setup(path)
        key = (setup.config, setup.layout, setup.driver)
        if key not in cache:
            cache[key] = setup.robot()
        row = audit(path, cache[key])
        results[str(path)] = row
        print(
            path, row["passed"], row.get("max_mm"), row.get("peak_braking_excess_mm_s")
        )
    save(args.out, results)
    raise SystemExit(0 if all(item["passed"] for item in results.values()) else 1)


if __name__ == "__main__":
    main()
