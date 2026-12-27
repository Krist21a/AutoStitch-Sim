"""Synthetic single-point IP experiment. No calibration files are written."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from perception.interaction import (
    Degenerate,
    align_normals,
    identify,
    interact,
    project,
)
from simulation.needle import settings
from simulation.sources import camera_rows


def trial(seed, eye, sigma):
    rng = np.random.default_rng(seed)
    row = camera_rows()[eye]
    w, h, fov = row[:3]
    f = max(w, h) / (2 * np.tan(0.5 * fov))
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    # The synthetic optical plant alone receives the scene transform.
    T = np.eye(4)
    T[:3] = row[3:].reshape(3, 4)
    A = np.diag([-1.0, -1.0, 1.0]) @ np.linalg.inv(T)[:3, :3]
    b = -A @ T[:3, 3]
    marker = rng.uniform(-0.003, 0.003, 3)
    center = np.array(settings()["center_m"]) + [0, 0, 0.006]

    def poses(n):
        return center + rng.uniform(-0.005, 0.005, (n, 3)), Rotation.from_rotvec(
            rng.uniform(-0.55, 0.55, (n, 3))
        ).as_matrix()

    def observe(xyz):
        return project(K, xyz @ A.T + b) + rng.normal(0, sigma, (len(xyz), 2))

    probes = []
    pos, rot = poses(6)
    for p, U in zip(pos, rot):
        probes.append(
            interact(K, p, rng.normal(size=3), lambda q: observe(q + U @ marker))
        )
    planes, normals, error = map(np.array, zip(*probes))
    guess = align_normals(planes, normals)
    p, U = poses(28)
    separated, joint = identify(K, guess, p, U, observe(p + U @ marker))
    hp, hU = poses(100)
    world = hp + hU @ marker
    camera = world @ A.T + b

    def score(model):
        R, t, m = model
        held = (hp + hU @ m) @ R.T + t
        delta = np.linalg.norm((camera - t) @ R - world, axis=1) * 1000
        return dict(
            rotation_deg=np.rad2deg(Rotation.from_matrix(R @ A.T).magnitude()),
            translation_mm=np.linalg.norm(t - b) * 1e3,
            marker_mm=np.linalg.norm(m - marker) * 1e3,
            mean_mm=np.mean(delta),
            p95_mm=np.percentile(delta, 95),
            reprojection_px=np.mean(
                np.linalg.norm(project(K, held) - project(K, camera), axis=1)
            ),
        )

    return dict(
        max_line_rms_px=error.max(), separate=score(separated), joint=score(joint)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    with (args.out / "trials.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for sigma in [0.0, 0.1, 0.35]:
            for eye in (0, 1):
                for seed in range(260909, 260919):
                    rec = dict(sigma=sigma, eye=eye, seed=seed)
                    try:
                        rec.update(trial(seed, eye, sigma))
                    except Degenerate as exc:
                        rec.update(failure=str(exc))
                    print(json.dumps(rec, allow_nan=False), file=f, flush=True)
