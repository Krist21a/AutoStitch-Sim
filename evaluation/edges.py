"""Deterministic boundary tests. All rejected random candidates remain in the audit."""

import json
import time
from pathlib import Path

import numpy as np

from control.guards import collision_kind, segment
from kinematics.chain import damp

from .run import Backend, Servo, actual, exp, init, log


def run(b, save):
    rng = np.random.default_rng(260909)
    s = Servo(b)
    q = init()
    g = np.array([actual(b, k)[0] for k in range(2)])
    for i in range(50):
        k = i % 2
        for tag in ["input", "unreachable", "conflict", "grip"]:
            t = g.copy()
            grip = q[:, 10].copy()
            if tag == "input":
                t[k, i % 3, i % 4] = np.nan if i % 2 else 100
            if tag == "unreachable":
                t[k, 0, 3] += rng.uniform(3, 20)
            if tag == "conflict":
                t[1, :3, 3] = t[0, :3, 3] + rng.normal(size=3) * 0.00001
            if tag == "grip":
                grip[k] = rng.uniform(0.65, 1.0)
            try:
                s.solve(t, grip)
                got = "accepted"
            except ValueError as e:
                got = str(e)
            save(tag, i, got == tag and np.array_equal(q, b.observe()), got)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = axis * (np.pi - rng.uniform(1e-10, 1e-4)) * (-1) ** i
        save(
            "pi",
            i,
            np.max(abs(exp(log(exp(angle))) - exp(angle))) < 1e-8,
            angle.tolist(),
        )
        a = rng.normal(size=3)
        l = rng.uniform(0.45214, 0.7) if i % 2 else -rng.uniform(0.01, 0.1)
        ok, d = segment(a, a + 0.45213 * axis, a + l * axis)
        save("segment", i, not ok and d > 0, d)
        x = q.copy()
        x[k, 6] = 0.2 - rng.uniform(0, 0.002) if i % 2 else rng.uniform(0, 0.002)
        b.set(x)
        v = np.zeros_like(q)
        v[k, 6] = 0.05 if i % 2 else -0.05
        # Check the unchanged 0..200 mm specification separately from assembly
        # clearance. At 198..200 mm the installed Si is already inside the guide.
        joint_state = x.copy()
        for _ in range(22):
            reason = b.check_increment(joint_state, v)
            if reason:
                break
            joint_state += v * b.m.opt.timestep
        save("limit", i, reason == "limit" and b.valid(joint_state), [x[k, 6], reason])
        for _ in range(22):
            reason = b.step(v)
            if reason:
                break
        side = "LR"[k]
        if i % 2 and x[k, 6] + v[k, 6] * b.m.opt.timestep <= 0.2 + 1e-10:
            expected = f"{side}p6guide/{side}p7shell"
        else:
            expected = "limit"
        save(
            "installed",
            i,
            reason == expected
            and b.valid(b.observe())
            and (not i % 2 or np.array_equal(x, b.observe())),
            [x[k, 6], reason, expected],
        )
        b.reset()
        x = q[k].copy()
        x[2] = rng.uniform(-1e-6, 1e-6)
        J = s.chains[k].state(x)[1][:, :6]
        dx, sv, lam = damp(J, np.ones(6) * 0.001)
        save(
            "singular",
            i,
            sv < 1e-5 and np.isfinite(dx).all() and lam > 0.001,
            [sv, lam],
        )
    counts = dict(self=0, arms=0, bench=0, scope=0)
    for i in range(20000):
        x = rng.uniform(*b.limits[:, :, :2].transpose(2, 0, 1))
        x[:, 9:] = 0
        b.set(x)
        v, pair = b.distance(0.001)
        kind = collision_kind(pair) if v < 0.001 else "clear"
        if kind in counts and counts[kind] < 50:
            old = b.observe()
            reason = b.step(np.zeros_like(old))
            save(
                kind,
                counts[kind],
                reason == pair and np.array_equal(old, b.observe()),
                [pair, v, x.tolist()],
            )
            counts[kind] += 1
        else:
            save("candidate", i, True, [kind, v, x.tolist()])
        if min(counts.values()) >= 50:
            break
    b.reset()
    return counts


if __name__ == "__main__":
    p = Path("runs/s2") / f"edges-{time.time_ns()}.jsonl"
    print(p, flush=True)
    failed = []
    with p.open("x", encoding="utf-8", newline="\n") as f:

        def save(tag, i, ok, info):
            print(json.dumps([tag, i, bool(ok), info]), file=f)
            if not ok:
                failed.append((tag, i))

        counts = run(Backend(), save)
    print(counts, len(failed), failed[:10])
    if failed or min(counts.values()) < 50:
        raise SystemExit(1)
