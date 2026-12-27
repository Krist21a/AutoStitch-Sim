"""Simulate the post-puncture test, retaining incomplete trials and exact inputs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from simulation.closure import holes_from_run
from simulation.tie import Tie, DT, END, N
from simulation.sources import sha, SCENE, asset

STRIDE = 200


def record(folder, source, load, friction):
    folder.mkdir(exist_ok=False, parents=True)
    holes = holes_from_run(source)
    b = Tie(holes, mu=friction, stress=load)
    nframes = round((20.25 if load else END) / (DT * STRIDE))
    start = time.perf_counter()
    info = dict(
        simulated=True,
        mode="post_puncture_feeders",
        dt_s=DT,
        stride=STRIDE,
        scene_sha256=sha(asset(SCENE)),
        s7_result_sha256=sha(source / "result.json") if source else None,
        params=dict(
            zip(
                ("turn", "mu", "pull_n", "drag_n", "iterations", "external_n"), b.params
            )
        ),
        planned_frames=nframes,
        complete=False,
    )
    records = []

    def sample(meta):
        free = np.array([b.w[k * N + b.n[k]] for k in (0, 1)])
        records.append(
            (
                b.ticks,
                b.p.copy(),
                b.n.copy(),
                b.u.copy(),
                b.port.copy(),
                b.stat.copy(),
                b.gap(),
                b.forces.copy(),
                b.balance(),
                free,
                meta,
            )
        )

    sample((np.nan, 0.0, 0))
    try:
        for i in range(nframes):
            sample(b.advance(STRIDE))
            if (i + 1) % 100 == 0:
                print(i + 1, b.ticks * DT, b.gap() * 1000, flush=True)
        info["complete"] = True
    except Exception as e:
        info["fault"] = str(e)
        raise
    finally:
        info["last_complete_step"] = records[-1][0]
        info["runtime_s"] = time.perf_counter() - start
        data = dict(
            zip(
                (
                    "ticks",
                    "p",
                    "n",
                    "u",
                    "port",
                    "stat",
                    "gap",
                    "forces",
                    "balance",
                    "free",
                    "meta",
                ),
                map(np.asarray, zip(*records)),
            )
        )
        np.savez_compressed(folder / "state.npz", h=holes, lip=b.lip, **data)
        info["state_sha256"] = sha(folder / "state.npz")
        (folder / "setup.json").write_text(json.dumps(info, indent=2) + "\n")
        print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--from-run", type=Path)
    parser.add_argument("--stress-mn", type=float, default=0.0)
    parser.add_argument("--mu", type=float, default=0.4)
    args = parser.parse_args()
    record(args.out, args.from_run, args.stress_mn * 0.001, args.mu)
