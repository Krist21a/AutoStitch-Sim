"""Diagnostics for configurations and goals before enabling motion."""

import numpy as np


def goal_guard(goals, active, chains):
    if np.shape(goals) != (2, 4, 4) or not np.isfinite(goals).all():
        return "input"
    for k, t in enumerate(goals):
        if not active[k]:
            continue
        r = t[:3, :3]
        if (
            np.max(abs(r.T @ r - np.eye(3))) > 1e-7
            or np.linalg.det(r) < 0
            or np.max(abs(t[3] - [0, 0, 0, 1])) > 1e-8
        ):
            return "input"
        if np.linalg.norm(t[:3, 3] - chains[k].A[0, :3, 3]) > 2:
            return "unreachable"
    if all(active) and np.linalg.norm(goals[0][:3, 3] - goals[1][:3, 3]) < 0.001:
        return "conflict"
    return ""


def collision_kind(pair):
    a, b = pair.split("/")
    if b == "bench" or b.startswith("stand_"):
        return "bench"
    if b.startswith("scope"):
        return "scope"
    return "self" if a[0] == b[0] else "arms"


def segment(a, end, c):
    axis = end - a
    if not np.isfinite(axis).all() or axis @ axis <= 0:
        raise ValueError("segment")
    l = (c - a) @ axis / (axis @ axis)
    p = a + np.clip(l, 0, 1) * axis
    return bool(0 < l < 1), np.linalg.norm(p - c)
