"""Independent scene oracle and bounded closed-loop evaluation."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.stats import qmc

from control.servo import Servo
from evaluation.parallel import run_pool, worker_backend
from evaluation.revision import revision
from kinematics.chain import Chain, error, exp, log
from simulation.backend import Backend, baseline, init, raw

spec = list(baseline()["arms"].values())
chains = [Chain(x) for x in spec]


def ref(k, q):
    f = np.array(spec[k]["scene_fixed_links"]).reshape(-1, 4, 4)
    turn = np.tile(np.eye(4), (10, 1, 1))
    turn[:, :3, :3] = R.from_euler("z", q[:10, None]).as_matrix()
    turn[6] = np.eye(4)
    turn[6, 2, 3] = q[6]
    t = np.eye(4)
    for j, m in enumerate(f[:10] @ turn):
        t = t @ m
        if j == 7:
            u = t[:3, 2].copy()
            d = np.array(spec[k]["scene_port_m"]) - t[:3, 3]
            e = (d @ u) * u - d
            length = d @ u
    t[:3, 3] += 0.0102 * t[:3, 1]
    t[:3, :3] = t[:3, :3] @ R.from_euler("xyz", [0, np.pi / 2, np.pi / 2]).as_matrix()
    return t, e, length


def actual(b, k):
    s = "LR"[k]
    t = np.eye(4)
    g = b.d.site(s + "tcp")
    t[:3, 3] = g.xpos
    t[:3, :3] = g.xmat.reshape(3, 3)
    a = b.d.site(s + "rod0").xpos
    u = b.d.site(s + "rod1").xpos - a
    d = b.d.site(s + "port").xpos - a
    l = u @ d / (u @ u)
    if not 0 < l < 1:
        raise ValueError("segment")
    return t, np.linalg.norm(d - l * u)


def record(b, k, q):
    t, J, e, D, l, u = chains[k].state(q)
    tr, er, _ = ref(k, q)
    g = b.d.site("LR"[k] + "tcp")
    p = np.linalg.norm(g.xpos - tr[:3, 3]) * 1000
    angle = np.linalg.norm(log(tr[:3, :3] @ g.xmat.reshape(3, 3).T)) * 180 / np.pi
    worst = 0
    for h in [1e-6, 5e-7]:
        for i, v in enumerate(np.eye(11) * h):
            plus, ep, _ = ref(k, q + v)
            minus, em, _ = ref(k, q - v)
            num = np.r_[error(plus, minus), ep - em] / (2 * h)
            ana = np.r_[J[:, i], D[:, i]]
            worst = max(worst, np.max(abs(ana - num) / (1e-5 + 1e-4 * abs(num))))
    return [p, angle, worst, float(np.linalg.cond(J)), float(np.linalg.norm(t - tr))]


def witness(k, rng):
    # Perturb the arm, then independently project the port onto the pre-wrist axis.
    x = init()[k] + rng.uniform(-1, 1, 11) * np.array(
        [0.001] * 6 + [0.00025] + [0.004] * 4
    )
    for _ in range(5):
        t, e, l = ref(k, x)
        if np.linalg.norm(e) < 1e-11:
            break
        d = np.stack(
            [(ref(k, x + v)[1] - e) * 1e7 for v in np.eye(11)[:6] * 1e-7], axis=1
        )
        x[:6] -= np.linalg.lstsq(d, e, rcond=1e-4)[0]
    if np.linalg.norm(e) > 1e-9 or not 0 < l < 0.45213:
        raise ValueError("projection")
    return x


def blend(t):
    x = min(1, t)
    return x * x * x * (10 - 15 * x + 6 * x * x)


def interpolate(start, delta, x):
    t = start.copy()
    t[:3, 3] += delta[:3] * x
    t[:3, :3] = exp(delta[3:] * x) @ start[:3, :3]
    return t


def trial(b, active, goals, grips, duration=0.4, hold=0.5, trace=None):
    b.reset()
    c = Servo(b)
    q = b.observe()
    first = [actual(b, k)[0] for k in range(2)]
    delta = [error(g, t) for g, t in zip(goals, first)]
    worst = np.zeros((2, 3))
    for k in range(2):
        if active[k]:
            sol = c.chains[k].ik(q[k], goals[k])
            if np.linalg.norm(error(goals[k], ref(k, sol)[0])) > 1e-6:
                raise ValueError("IK")
    min_gap = 0.03
    peak_accel = 0.0
    prev = np.zeros_like(q)
    for i in range(round((duration + hold) * 100)):
        x = blend((i + 1) * 0.01 / duration)
        target = [interpolate(t, d, x) for t, d in zip(first, delta)]
        if i > duration * 100 + 1 and np.max(abs(c.prev)) < 1e-7:
            v = np.zeros((2, 11))
        else:
            v = c.solve(target, q[:, 10] + x * (grips - q[:, 10]), active)
        min_gap = min(min_gap, c.diag.get("distance", (0.03,))[0])

        def sample():
            nonlocal peak_accel, prev
            x = b.d.qvel[b.index]
            speed = np.column_stack((x[:, :10], x[:, 10] - x[:, 11]))
            change = abs(raw(speed - prev))
            peak_accel = max(peak_accel, float(change.max() / b.m.opt.timestep))
            if np.any(change > c.acc.reshape(2, 11) * b.m.opt.timestep + 1e-9):
                raise ValueError("accel_feedback")
            prev = speed
            if trace is not None:
                trace.append(
                    dict(
                        t=b.d.time,
                        q=b.observe().tolist(),
                        dq=speed.tolist(),
                        status=c.diag,
                        min_gap=min_gap,
                        peak_accel=peak_accel,
                    )
                )
            a = blend(b.d.time / duration)
            for k in range(2):
                t, r = actual(b, k)
                err = error(interpolate(first[k], delta[k], a), t)
                worst[k] = np.maximum(
                    worst[k],
                    [
                        np.linalg.norm(err[:3]) * 1000,
                        np.linalg.norm(err[3:]) * 180 / np.pi,
                        r * 1000,
                    ],
                )

        c.apply(v, sample)
    if np.any(worst > [0.2, 0.5, 0.1]):
        raise ValueError("tracking " + str(worst))
    return worst.tolist()


def job(task, *, out):
    b = worker_backend()
    idx, seed, count, mode = task
    rng = np.random.default_rng(seed)
    stats = {}

    def write(group, n, obj):
        print(json.dumps(dict(group=group, n=n, **obj)), file=f, flush=True)
        stats[group] = stats.get(group, 0) + 1

    with (out / f"worker-{idx}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        if mode in ("all", "fk"):
            for k, c in enumerate(chains):
                samples = qmc.LatinHypercube(11, seed=rng).random(count * 120)
                n = 0
                for sample in samples:
                    q = init()
                    q[k] = c.limits[:, 0] + sample * (c.limits[:, 1] - c.limits[:, 0])
                    q[k, 10] = sample[10] * 0.6
                    if not b.valid(q):
                        write("excluded", n, dict(k=k, q=q[k].tolist(), why="limits"))
                        continue
                    b.set(q)
                    v, pair = b.distance(0.001)
                    if v < 0.001:
                        write("excluded", n, dict(k=k, q=q[k].tolist(), why=pair))
                        continue
                    result = record(b, k, q[k])
                    write(
                        "fk" + str(k),
                        n,
                        dict(
                            q=q[k].tolist(),
                            metrics=result,
                            ok=bool(np.all(np.array(result[:3]) <= [0.05, 0.1, 1])),
                        ),
                    )
                    n += 1
                    if n == count:
                        break
        if mode in ("all", "motion"):
            for n in range(count):
                x = np.stack([witness(k, rng) for k in range(2)])
                for active in [(True, False), (False, True), (True, True)]:
                    dest = np.where(np.array(active)[:, None], x, init())
                    group = "motion" + str(active.index(True) if not all(active) else 2)
                    goals = [ref(k, d)[0] for k, d in enumerate(dest)]
                    obj = dict(targets=np.array(goals).tolist(), witness=dest.tolist())
                    try:
                        for u in np.linspace(0, 1, 11):
                            z = init() * (1 - u) + u * dest
                            b.set(z)
                            if (
                                not b.valid(z)
                                or b.distance(0.001)[0] < 0.001
                                or max(actual(b, k)[1] for k in range(2)) > 0.0001
                            ):
                                raise ValueError("witness")
                        obj.update(
                            metrics=trial(b, active, goals, dest[:, 10]), ok=True
                        )
                    except ValueError as e:
                        obj.update(
                            ok=False,
                            why=str(e),
                            time=b.d.time,
                            feedback=b.observe().tolist(),
                        )
                    write(group, n, obj)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["s2"], default="s2")
    p.add_argument("--seed", default=260909, type=int)
    p.add_argument("--out", type=Path, default=Path("runs/s2"))
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--mode", choices=["all", "fk", "motion"], default="all")
    a = p.parse_args()
    out = a.out / str(time.time_ns())
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                cmd=sys.argv,
                git=revision(),
                seed=a.seed,
                count=a.count,
            )
        ),
        encoding="utf-8",
        newline="\n",
    )
    tasks = [
        (i, s, len(range(i, a.count, a.workers)), a.mode)
        for i, s in enumerate(np.random.SeedSequence(a.seed).spawn(a.workers))
    ]
    print(run_pool(job, tasks, out, a.workers))
    data = [
        json.loads(row)
        for p in sorted(out.glob("worker*"))
        for row in p.open(encoding="utf-8")
    ]
    for g in sorted({d["group"] for d in data}):
        sub = [d for d in data if d["group"] == g]
        print(g, len(sub), sum(x.get("ok", False) for x in sub))
    if any(not d.get("ok", True) for d in data):
        sys.exit(1)
