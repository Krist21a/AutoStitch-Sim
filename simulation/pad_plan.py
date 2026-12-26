"""Rigid transforms for the right-drive, left-draw cycle on the scene pad."""

import numpy as np
from scipy.optimize import root
from kinematics.chain import Chain, error, exp
from simulation.backend import baseline, init
from simulation.needle import geometry

START, EXCHANGE, END = 0.63, np.pi, 5.72
LIFT = 0.011
OPEN = 0.27


def needle_at(o, theta):
    W = np.eye(4)
    W[:3, :3] = exp([0, theta, 0]) @ np.eye(3)[:, [2, 0, 1]]
    W[:3, 3] = o
    return W


def grasp(k, o, theta):
    markers = geometry()[2]
    span = np.pi / 2 - np.arctan2(markers[-1, 1], markers[-1, 0])
    a = theta - span * (2.5 if not k else 21.5) / 24
    radial = np.array([np.cos(a), 0.0, -np.sin(a)])
    z = np.array([0.0, -1.0, 0.0]) - (0.22 if not k else 0.48) * radial
    z /= np.linalg.norm(z)
    y = (1 if k else -1) * np.cross(z, [-np.sin(a), 0, -np.cos(a)])
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    T[:3, 3] = o + np.linalg.norm(markers[0]) * radial + 0.0029 * z
    return T


def shifted(t, v):
    p = t.copy()
    p[:3, 3] += v
    return p


def park(k, o):
    g = grasp(k, o, EXCHANGE)
    return shifted(g, -0.01 * g[:3, 2] + np.array([0.013 if k else -0.013, 0, LIFT]))


def ready(o):
    # Simulation reset with an already loaded right instrument. Keep two
    # redundant joints fixed in this IK only. Never used as a motion command.
    q = init()
    q[:, 10] = (OPEN, 0.105)
    preload = o + [0.0009, 0, 0.0025]
    for k, spec in enumerate(baseline()["arms"].values()):
        c = Chain(spec)
        goal = park(0, o) if not k else grasp(1, preload, START)
        seed = c.ik(q[k], grasp(k, o, START if k else EXCHANGE))

        def residual(x):
            t, _, e, _ = c.linear(np.r_[x, q[k, 10]])
            return np.r_[
                error(goal, t) * [100, 100, 100, 1, 1, 1],
                e * 100,
                (x[6] - (0.103 if k else 0.043)) * 4,
                x[5] - q[k, 5] + (0 if k else 0.25),
            ]

        result = root(residual, seed[:10])
        q[k, :10] = result.x
        if np.linalg.norm(result.fun) > 1.0e-7 or not c.within(q[k]):
            raise ValueError("Invalid preloaded reset")
    return q, needle_at(preload, START)
