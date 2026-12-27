"""Offline vertical gap at distal mesh vertices over the rasterized pad patch."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from evaluation.suture_setup import Setup
from simulation.wound import STEP, XY, surface


@njit(cache=True)
def minimum(vertices, rot, offset, terrain, high, origin, step, best):
    # Reject vertices that cannot improve the minimum even at the highest
    # point on the patch. Only vertices over the patch enter the statistic.
    for x, y, z in vertices:
        wz = offset[2] + rot[6] * x + rot[7] * y + rot[8] * z
        if wz >= high + best:
            continue
        u = (offset[0] + rot[0] * x + rot[1] * y + rot[2] * z - origin[0]) / step
        v = (offset[1] + rot[3] * x + rot[4] * y + rot[5] * z - origin[1]) / step
        if u < 0 or v < 0 or u >= terrain.shape[0] - 1 or v >= terrain.shape[1] - 1:
            continue
        i, j = int(u), int(v)
        a, b = u - i, v - j
        h = (1 - a) * ((1 - b) * terrain[i, j] + b * terrain[i, j + 1]) + a * (
            (1 - b) * terrain[i + 1, j] + b * terrain[i + 1, j + 1]
        )
        best = min(best, wz - h)
    return best


def clearance(folder):
    bench = Setup(folder).robot()
    m, d = bench.m, bench.d
    mesh = []
    for side in "LR":
        for name in (
            "roll_4670",
            "wrist_pitch_0091",
            "wrist_yaw_0091",
            "tip_006_1",
            "tip_006_2",
        ):
            g = m.geom(side + name)
            idx = g.dataid[0]
            start = m.mesh_vertadr[idx]
            mesh.append((g.id, m.mesh_vert[start : start + m.mesh_vertnum[idx]]))
    from evaluation.flex_audit import RecordedSurface

    skin = RecordedSurface(folder)
    reference_high = surface()[0].max()
    best = np.full(len(mesh), np.inf)
    at = np.full(len(mesh), -1)
    with (folder / "steps.jsonl").open(encoding="utf-8") as f:
        for count, line in enumerate(f, 1):
            if not line.endswith("\n"):
                break
            item = json.loads(line)
            grid = skin.grid(count - 1)
            high = reference_high
            if skin.pad is not None:
                high += max(0.0, skin.deltas[count - 1, :, :, 2].max())
            bench.set(np.asarray(item["q"]))
            for i, (id_, vertices) in enumerate(mesh):
                if d.geom_xpos[id_, 2] - m.geom_rbound[id_] >= high + best[i]:
                    continue
                gap = minimum(
                    vertices,
                    d.geom_xmat[id_],
                    d.geom_xpos[id_],
                    grid,
                    high,
                    XY,
                    STEP,
                    best[i],
                )
                if gap < best[i]:
                    best[i] = gap
                    at[i] = item["step"]
    records = {
        m.geom(g).name: dict(vertical_mm=1000 * float(v), step=int(k))
        for (g, _), v, k in zip(mesh, best, at, strict=True)
    }
    return dict(ticks=count, minimum_mm=float(1000 * best.min()), meshes=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = clearance(args.folder)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.folder / "clearance.json").write_text(
        text + "\n", encoding="utf-8", newline="\n"
    )
    print(text)
    raise SystemExit(int(report["minimum_mm"] <= 0))
