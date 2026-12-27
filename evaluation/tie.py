"""Simulate the post-puncture test, retaining incomplete trials and exact inputs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from simulation.closure import holes_from_run
from simulation.sources import SCENE, sha, input_sha
from simulation.tie import DT, END, N, Tie

STRIDE = 200


def record(
    folder,
    source,
    load,
    friction,
    turn=-3.0,
    iterations=36,
    cinch=0.001,
    pad="original",
    portable_holes=False,
):
    folder.mkdir(exist_ok=False, parents=True)
    if portable_holes:
        from simulation.closure import validate_holes
        from simulation.portable import arrays

        if source is not None:
            raise ValueError("Choose one source of measured holes")
        holes = validate_holes(arrays("right_holes")[0], entry=0)
    else:
        holes = holes_from_run(source)
    kind = Tie
    if pad == "flex":
        from simulation.flex_tie import FlexTie

        kind = FlexTie
    b = kind(holes, mu=friction, stress=load, turn=turn, iters=iterations, cinch=cinch)
    nframes = round((20.25 if load else END) / (DT * STRIDE))
    start = time.perf_counter()
    info = dict(
        simulated=True,
        mode="post_puncture_feeders",
        pad=pad,
        portable_holes=portable_holes,
        flex=b.soft.cfg if pad == "flex" else None,
        bridge_segments=len(b.p) // 2 - N - 1,
        dt_s=DT,
        stride=STRIDE,
        scene_sha256=input_sha(SCENE),
        s7_result_sha256=sha(source / "result.json") if source else None,
        params=dict(
            zip(
                (
                    "turn",
                    "mu",
                    "pull_n",
                    "drag_n",
                    "iterations",
                    "external_n",
                    "cinch_n",
                ),
                b.params,
            )
        ),
        planned_frames=nframes,
        complete=False,
    )
    records = []
    volumes = []
    timing = []
    checks = []

    def sample(meta):
        if pad == "flex":
            volumes.append(b.soft.nodes.copy())
            checks.append(
                (b.soft.min_volume, b.soft.min_gap, b.least_skin if b.ticks else np.nan)
            )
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
            begin = time.perf_counter()
            stats = b.advance(STRIDE)
            timing.append((time.perf_counter() - begin) * 1000)
            sample(stats)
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
        if volumes:
            data.update(nodes=np.stack(volumes), pad_checks=np.asarray(checks))
        np.savez_compressed(
            folder / "state.npz",
            h=holes,
            lip=b.lip,
            physics_ms=np.asarray(timing),
            **data,
        )
        info["state_sha256"] = sha(folder / "state.npz")
        (folder / "setup.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    ports = parser.add_mutually_exclusive_group()
    ports.add_argument("--from-run", type=Path)
    ports.add_argument("--portable-holes", action="store_true")
    parser.add_argument("--stress-mn", type=float, default=0.0)
    parser.add_argument("--mu", type=float, default=0.4)
    parser.add_argument(
        "--cinch-mn", type=float, choices=(1.0, 2.0, 4.0, 6.0, 8.0), default=1.0
    )
    parser.add_argument("--turn", type=float, choices=(-3.0, -5.0, 3.0), default=-3.0)
    parser.add_argument("--iterations", type=int, choices=(36, 54, 72), default=36)
    parser.add_argument("--pad", choices=("original", "flex"), default="original")
    args = parser.parse_args()
    record(
        args.out,
        args.from_run,
        args.stress_mn * 0.001,
        args.mu,
        args.turn,
        args.iterations,
        args.cinch_mn * 0.001,
        args.pad,
        args.portable_holes,
    )
