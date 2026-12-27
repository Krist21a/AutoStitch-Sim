"""Fixed 10 s bimanual trajectories with translation, orientation and grip."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .parallel import run_pool, worker_backend
from .run import Servo, actual, error, interpolate


def one(index, *, out):
    b = worker_backend()
    b.reset()
    rng = np.random.default_rng(np.random.SeedSequence([260909, 10, index]))
    initial = [actual(b, i)[0] for i in (0, 1)]
    grip = b.observe()[:, 10]
    s = Servo(b)
    worst = np.zeros((2, 4))
    trace = []
    move = np.zeros((2, 6))
    for k in range(2):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        if index % 2 == k:
            move[k, :3] = direction * 0.001
        else:
            move[k, 3:] = direction * 0.05

    def profile(t):
        return np.sin(t * np.pi / 5) ** 3

    def sample():
        t = b.d.time
        x = profile(t)
        for k in range(2):
            pose, r = actual(b, k)
            err = error(interpolate(initial[k], move[k], x), pose)
            worst[k] = np.maximum(
                worst[k],
                [
                    np.linalg.norm(err[:3]) * 1e3,
                    np.linalg.norm(err[3:]) * 180 / np.pi,
                    r * 1e3,
                    abs(b.observe()[k, 10] - grip[k] - 0.05 * x),
                ],
            )

    why = ""
    try:
        for j in range(1000):
            v = profile((j + 1) * 0.01)
            targets = [interpolate(initial[i], move[i], v) for i in (0, 1)]
            dq = s.solve(targets, grip + 0.05 * v)
            s.apply(dq, sample)
            trace.append(
                np.r_[
                    b.d.time,
                    b.observe().ravel(),
                    dq.ravel(),
                    s.diag["sigma"],
                    s.diag["distance"][0],
                    worst.ravel(),
                ]
            )
    except ValueError as e:
        why = str(e)
    np.savez_compressed(out / f"{index}.npz", move=move, trace=trace)
    result = dict(
        index=index,
        why=why,
        steps=len(trace),
        worst=worst.tolist(),
        ok=bool(len(trace) == 1000 and np.all(worst[:, :3] <= [0.2, 0.5, 0.1])),
    )
    (out / f"{index}.json").write_text(
        json.dumps(result), encoding="utf-8", newline="\n"
    )
    print(result, flush=True)
    return result["ok"]


if __name__ == "__main__":
    out = Path("runs/s2") / ("continuous-" + str(time.time_ns()))
    out.mkdir(parents=True)
    print(out, flush=True)
    passed = run_pool(one, range(40), out, 6, chunksize=1)
    if not all(passed):
        sys.exit(1)
