"""World and tool axes. Targets and timing are fixed before the controller runs."""

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

from .run import Backend, actual, exp, init, trial


def one(task):
    n, mode, size, sign, axis = task
    b.reset()
    goals = []
    for k in (0, 1):
        t = actual(b, k)[0]
        u = np.array(axis, dtype=float) / np.linalg.norm(axis) * sign
        if mode == "xyz":
            t[:3, 3] += u * size * 0.001
        elif mode == "tool":
            t[:3, :3] = t[:3, :3] @ exp(u * np.deg2rad(size))
        else:
            t[:3, :3] = exp(u * np.deg2rad(size)) @ t[:3, :3]
        goals.append(t)
    result = dict(
        n=n,
        mode=mode,
        size=size,
        sign=sign,
        axis=axis,
        targets=np.array(goals).tolist(),
    )
    try:
        duration = (0.8 + size * 0.12) if mode == "xyz" else (1.0 + size * 0.15)
        result.update(
            metrics=trial(b, [True, True], goals, init()[:, 10], duration), ok=True
        )
    except ValueError as e:
        result.update(ok=False, reason=str(e), t=b.d.time, q=b.observe().tolist())
    (out / f"{n}.json").write_text(json.dumps(result))
    print(n, mode, size, sign, axis, result["ok"], result.get("reason"), flush=True)
    return result["ok"]


if __name__ == "__main__":
    out = Path("runs/s2") / ("directions-" + str(time.time_ns()))
    out.mkdir()
    print(out, flush=True)
    b = Backend()
    tasks = []
    for mode in ["xyz", "world", "tool"]:
        for size in [1, 5, 10] if mode == "xyz" else [5, 15]:
            for sign in [-1, 1]:
                for axis in [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -1, 1]]:
                    tasks.append((len(tasks), mode, size, sign, axis))
    with mp.get_context("fork").Pool(5) as pool:
        passed = pool.map(one, tasks, chunksize=1)
    if not all(passed):
        sys.exit(1)
