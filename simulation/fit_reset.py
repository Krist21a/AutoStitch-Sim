import numpy as np
from scipy.optimize import least_squares

from simulation.backend import Backend, logical
from simulation.sources import START, asset


def fit():
    b = Backend()

    q0 = logical(
        np.loadtxt(asset(START), delimiter=",", encoding="utf-8")[0].reshape(2, 11)
    )
    q = q0.copy()
    for k, s in enumerate("LR"):
        target = b.d.site(s + "tcp").xpos.copy()
        port = b.d.site(s + "port").xpos.copy()
        rot = b.d.site(s + "tcp").xmat.copy()

        def cost(x):
            q[k, :10] = x
            b.set(q)
            p = b.d.site(s + "rod0").xpos
            u = b.d.site(s + "rod1").xpos - p
            return np.r_[
                np.cross(p - port, u) / 0.45213,
                b.d.site(s + "tcp").xpos - target,
                (b.d.site(s + "tcp").xmat - rot) * 0.02,
                (x - q0[k, :10]) * 1e-6,
                max(0.006 - b.distance(0.006)[0], 0),
            ]

        # check per-side conflicts independently
        pairs = b.pairs.copy()
        mask = np.array([b.m.geom(i).name.startswith(s) for i, j in pairs])
        b.ii, b.jj = b.pairs[mask].T
        b.r = b.m.geom_rbound[b.ii] + b.m.geom_rbound[b.jj]
        old = b.pairs
        b.pairs = pairs[mask]
        res = least_squares(cost, q0[k, :10], max_nfev=150, gtol=1e-13)
        print(res.cost, cost(res.x), b.distance(), q[k].tolist())
        b.pairs = old
    print("delta", (q - q0).tolist())


if __name__ == "__main__":
    fit()
