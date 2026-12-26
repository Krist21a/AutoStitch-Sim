"""Control sensitivity test from a stopped stereo pair on the preloaded bench."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from perception.frame import capture
from perception.render import Rig
from simulation.suture import PadBench
from teleoperation.suture import RunningSuture


def challenge(out):
    out.mkdir(parents=True, exist_ok=False)
    b = PadBench()
    ctrl = RunningSuture(b)
    rig = Rig(b)
    results = []
    try:
        for shift in [-3, 0, 3, None]:
            b.reset()
            ctrl.reset()
            for _ in range(10):
                ctrl.update({70}, 0, 2)
            if not ctrl.pending or ctrl.c.prev.any():
                raise ValueError("Missing stopped exposure")
            if not results:
                fixed = b.observe().copy()
                orig = rig.pair()
            if not np.array_equal(fixed, b.observe()):
                raise ValueError("Changed joint state")
            if shift is None:
                pair = [orig[0].copy(), np.zeros_like(orig[1])]
            else:
                pair = [np.roll(frame, shift, axis=1) for frame in orig]
            ctrl.receive(capture(ctrl, pair))
            Image.fromarray(np.hstack(pair)).save(out / f"shift-{shift}.png")
            change = ctrl.plan[0].pose[1, :3, 3] - ctrl.start[1, :3, 3]
            results.append(
                dict(
                    horizontal_px=shift,
                    fault=ctrl.fault,
                    delta_mm=(1000 * change).tolist(),
                    observations=len(ctrl.observations),
                )
            )
    finally:
        rig.close()
    # The +X axis of this unmirrored scene points toward decreasing pixel x.
    dx = [x["delta_mm"][0] for x in results[:3]]
    passed = bool(
        dx[0] < dx[1] < dx[2]
        and all(not x["fault"] and x["observations"] == 1 for x in results[:3])
        and results[-1]["fault"].startswith("Optical stop")
        and not any(results[-1]["delta_mm"])
    )
    data = dict(passed=passed, fixed_q=fixed.tolist(), trials=results)
    (out / "sensitivity.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(results, indent=2))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    raise SystemExit(int(not challenge(parser.parse_args().out)))
