"""Independent surface samples for recorded, instrumented S7 trials."""

import numpy as np
from numba import njit

from simulation.closure import ground
from simulation.flexpad import FlexPad, interpolate, weights
from simulation.wound import STEP, XY, surface


@njit(cache=True)
def sample(reference, deltas, grid, points):
    """Map the four surrounding world sample sites back to material space."""
    z = np.empty(len(points))
    xy = np.empty((4, 2))
    for i in range(len(points)):
        x, y = points[i, 0], points[i, 1]
        if np.max(np.abs(deltas[i])) <= 1e-13:
            z[i] = ground(grid, x, y)
            continue
        u, v = (x - XY[0]) / STEP, (y - XY[1]) / STEP
        a, b = u - int(u), v - int(v)
        for j in range(4):
            xy[j, 0] = XY[0] + STEP * (int(u) + j // 2)
            xy[j, 1] = XY[1] + STEP * (int(v) + j % 2)
        sites, coeff = weights(reference + deltas[i], xy)
        disp = interpolate(deltas[i].reshape(-1, 3), sites, coeff)
        z[i] = 0.0
        for j in range(4):
            level = (
                ground(grid, xy[j, 0] - disp[j, 0], xy[j, 1] - disp[j, 1]) + disp[j, 2]
            )
            z[i] += level * (a if j // 2 else 1 - a) * (b if j % 2 else 1 - b)
    return z


class RecordedSurface:
    def __init__(self, folder):
        from .suture_setup import Setup

        self.pad = None
        if Setup(folder).pad == "flex":
            self.pad = FlexPad()
            with np.load(folder / "surface.npz") as data:
                self.deltas = data["delta"]
            if (
                self.deltas.shape[1:] != self.pad.delta.shape
                or not np.isfinite(self.deltas).all()
            ):
                raise ValueError("Malformed 3D surface history")

    def grid(self, i):
        if self.pad is None:
            return surface()[0]
        delta = self.deltas[i]
        if np.max(np.abs(delta)) <= 1e-13:
            return surface()[0]
        self.pad.delta[:] = delta
        self.pad.raster()
        return self.pad.grid

    def levels(self, points):
        if self.pad is None:
            return None
        if len(self.deltas) != len(points):
            raise ValueError("Missing surface state")
        return sample(self.pad.rest, self.deltas, surface()[0], points)


def shaft_check(folder):
    """Audit all 24 chords of the free needle against the moving pad.

    Intended puncture is not a rigid-body collision. Look for a discontinuous
    centreline or an immersion outside the measured passages instead.
    """
    import json

    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    from simulation.needle import geometry

    report = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if not report["passed"] or report["pad"] != "flex":
        raise ValueError("A successful flex suture audit is required")
    skin = RecordedSurface(folder)
    with (folder / "steps.jsonl").open(encoding="utf-8") as stream:
        wire = np.asarray([json.loads(row)["wire"] for row in stream])
    rot = Rotation.from_quat(wire[:, [4, 5, 6, 3]]).as_matrix()
    markers = geometry()[2]
    angle = np.linspace(
        *np.unwrap(np.arctan2(markers[:, 1], markers[:, 0]))[[0, -1]], 25
    )
    local = np.zeros((49, 3))
    local[::2, :2] = np.column_stack((np.cos(angle), np.sin(angle))) * np.linalg.norm(
        markers[0]
    )
    local[1::2] = 0.5 * (local[0:-1:2] + local[2::2])
    nodes = np.einsum("ijk,pk->ipj", rot, local) + wire[:, None, :3]
    depth = (
        np.column_stack([skin.levels(nodes[:, j]) for j in range(49)]) - nodes[:, :, 2]
    )
    motion = np.linalg.norm(np.diff(nodes, axis=0), axis=2)
    off = depth > 0
    distances = []
    for row in report["rows"]:
        a, b = row["tip_steps"][0], row["tail_steps"][-1]
        off[a : b + 1] = False
        tree = cKDTree(nodes[a : row["tip_steps"][-1] + 1, 0])
        inside = nodes[a : b + 1][depth[a : b + 1] > 0]
        distances.append(float(tree.query(inside)[0].max() * 1e3))
    result = {
        "cycles": len(wire),
        "samples_per_cycle": len(local),
        "maximum_step_mm": float(motion.max() * 1e3),
        "max_centerline_depth_mm": float(depth.max() * 1e3),
        "outside_passage_samples": int(off.sum()),
        "max_distance_to_tip_path_mm_by_stitch": distances,
        "passed": bool(
            not off.any() and motion.max() < 0.0005 and np.isfinite(depth).all()
        ),
    }
    (folder / "shaft.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    passed = True
    for folder in parser.parse_args().folders:
        result = shaft_check(folder)
        print(folder, result, flush=True)
        passed &= result["passed"]
    raise SystemExit(int(not passed))
