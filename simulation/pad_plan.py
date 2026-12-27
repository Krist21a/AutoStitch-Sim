"""Rigid transforms for the two possible drive directions on the scene pad."""

import numpy as np
from scipy.optimize import root

from kinematics.chain import Chain, error, exp
from simulation.backend import init
from simulation.mounts import REFERENCE, layout, mount_seed
from simulation.needle import geometry

START, EXCHANGE, END = 0.63, np.pi, 5.72
LIFT = 0.011
OPEN = 0.27


def needle_at(o, theta, entry=1):
    W = np.eye(4)
    # The tip starts at the entry side. Reverse the needle plane normal and
    # the signed arc for opposite entry using a proper rotation in SO(3).
    sign = 1 if entry else -1
    W[:3, :3] = (
        exp([0, sign * theta, 0]) @ np.eye(3)[:, [2, 0, 1]] @ np.diag([1, sign, sign])
    )
    W[:3, 3] = o
    return W


def grasp(site, o, theta, entry=1, *, profile=None):
    markers = geometry()[2]
    span = np.pi / 2 - np.arctan2(markers[-1, 1], markers[-1, 0])
    driving = site == entry
    sign = 1 if entry else -1
    if profile is None:
        segment = 21.5 if driving else 2.5
        tilt = 0.48 if driving else (0.22 if entry else 0.36)
    else:
        role = "driver" if driving else "receiver"
        segment = profile[role + "_segment"]
        tilt = profile[role + "_tilt"]
    a = theta - span * segment / 24
    radial = np.array([sign * np.cos(a), 0.0, -np.sin(a)])
    z = np.array([0.0, -1.0, 0.0]) - tilt * radial
    z /= np.linalg.norm(z)
    y = (1 if driving else -1) * np.cross(z, [-sign * np.sin(a), 0, -np.cos(a)])
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    T[:3, 3] = o + np.linalg.norm(markers[0]) * radial + 0.0029 * z
    return T


def shifted(t, v):
    p = t.copy()
    p[:3, 3] += v
    return p


def park(site, o, entry=1, *, profile=None):
    g = grasp(site, o, EXCHANGE, entry, profile=profile)
    return shifted(g, -0.01 * g[:3, 2] + np.array([0.013 if site else -0.013, 0, LIFT]))


def ready(o, driver=1, mounting=REFERENCE, *, upright=None):
    # Simulation reset with an already loaded instrument. Keep two
    # redundant joints fixed in this IK only. Never used as a motion command.
    specs, sites = layout(mounting)
    entry = sites[driver]
    if upright is None:
        q = init() if mounting == REFERENCE else mount_seed(driver)
    else:
        from .upright import loaded

        specs = upright.arm_specs
        q = np.zeros((2, 11))
    profile = upright.fixture["suture"] if upright is not None else None
    q[:, 10] = OPEN
    q[driver, 10] = 0.105
    preload = o + [0.0009 if entry else -0.0009, 0, 0.0025]
    for k, spec in enumerate(specs.values()):
        site = sites[k]
        c = Chain(spec)
        goal = (
            grasp(site, preload, START, entry, profile=profile)
            if k == driver
            else park(site, o, entry, profile=profile)
        )
        if upright is not None:
            arm = upright.fixture["arms"]["LR"[k]]
            q[k] = loaded(c, arm, goal, q[k, 10], k == driver)
            continue
        if mounting != REFERENCE and site == 0:
            seed = q[k].copy()
            insert = 0.085
            fixed = 7
            reference = seed[fixed]
        else:
            seed = c.ik(q[k], grasp(site, o, START if k == driver else EXCHANGE, entry))
            insert = (0.103 if site else 0.043) if entry else (0.062 if site else 0.116)
            fixed = 5
            reference = q[k, 5] - (0 if site else 0.25)

        def residual(x):
            t, _, e, _ = c.linear(np.r_[x, q[k, 10]])
            return np.r_[
                error(goal, t) * [100, 100, 100, 1, 1, 1],
                e * 100,
                (x[6] - insert) * 4,
                x[fixed] - reference,
            ]

        result = root(residual, seed[:10])
        q[k, :10] = result.x
        if np.linalg.norm(result.fun) > 1.0e-7 or not c.within(q[k]):
            raise ValueError("Invalid preloaded reset")
    return q, needle_at(preload, START, entry)
