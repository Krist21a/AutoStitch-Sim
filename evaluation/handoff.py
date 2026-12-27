"""Exact stopped S7 states for paired solver studies only. No controller loads these."""

from pathlib import Path

import mujoco as mj
import numpy as np

from simulation.mounts import CONFIGS, INSTALLED
from simulation.suture import LeftDriveBench, PadBench

STATE = mj.mjtState.mjSTATE_INTEGRATION


def state(obj):
    y = np.empty(mj.mj_stateSize(obj.m, STATE))
    mj.mj_getState(obj.m, obj.d, y, STATE)
    return y


def snapshot(b):
    p, t = b.pad, b.thread
    s = p.soft
    a = {
        "robot": state(b),
        "needle": state(b.needle),
        "volume": state(s),
        "driver": b.driver,
        "anchor": b.anchor,
        "line": t.line,
        "last_jaws": b.needle.last,
        "loads": b.needle.load,
        "caps": t.caps,
        "stats": t.stats,
        "reserve": t.available,
        "grid": s.grid,
        "steps": s.steps,
        "min_volume": s.min_volume,
        "min_gap": s.min_gap,
        "reaction": p.reaction,
        "delta": s.delta,
    }
    for name in (
        "tip",
        "tail",
        "last",
        "last_depth",
        "load",
        "tip_force",
        "tension",
        "max_depth",
        "depression",
        "peak",
    ):
        a[name] = np.asarray(getattr(p, name))
    for i, (x, prev, length) in enumerate(t.spans):
        a[f"x{i}"], a[f"prev{i}"], a[f"length{i}"] = x, prev, length
    for i, path in enumerate(p.paths):
        a[f"path{i}"] = np.asarray(path)
    return a


def restore(path):
    with np.load(Path(path) / "handoff.npz", allow_pickle=False) as data:
        a = dict(data)
    b = (LeftDriveBench if a["driver"] == 0 else PadBench)(
        CONFIGS[INSTALLED], layout="upright", pad="flex", finishing=True
    )
    t, p = b.thread, b.pad
    s = p.soft
    for obj, key in ((b, "robot"), (b.needle, "needle"), (s, "volume")):
        mj.mj_setState(obj.m, obj.d, a[key], STATE)
        mj.mj_forward(obj.m, obj.d)
    s.disp.reshape(-1, 3)[s.free] = s.d.qpos[s.dofs]
    np.add(s.ref, s.disp, out=s.nodes)
    s.delta[:] = s.disp.reshape(-1, 3)[s.top]
    s.grid[:] = a["grid"]
    s.steps = int(a["steps"])
    s.min_volume, s.min_gap = float(a["min_volume"]), float(a["min_gap"])
    s._moving = np.max(np.abs(s.delta)) > 1e-13
    b.skin.update(s)
    b.needle.last, b.needle.load = a["last_jaws"], a["loads"]
    p.tip, p.tail = list(a["tip"]), list(a["tail"])
    p.paths = [list(a[f"path{i}"]) for i in range(3)]
    for name in ("last", "last_depth", "load", "tip_force", "reaction"):
        setattr(p, name, a[name])
    for name in ("tension", "max_depth", "depression", "peak"):
        setattr(p, name, float(a[name]))
    p.mapping = s.map(p.last[:1], current=True)
    t.line, t.caps, t.stats, t.available = (
        a["line"],
        a["caps"],
        a["stats"],
        float(a["reserve"]),
    )
    t.spans = [(a[f"x{i}"], a[f"prev{i}"], float(a[f"length{i}"])) for i in range(4)]
    t.open_span = 3
    b.draw_material()
    for name, v in snapshot(b).items():
        if not np.array_equal(v, a[name]):
            raise ValueError("State mismatch restoring " + name)
    return b
