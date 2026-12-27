"""Equal-height, outward-shoulder installation for inspection and suturing."""

import mujoco as mj
import numpy as np
import yaml
from scipy.optimize import root

from kinematics.chain import Chain, error
from simulation.backend import Backend
from simulation.mounts import CONFIGS, INSTALLED
from simulation.sources import ROOT
from simulation.wound import rows


def unloaded(chain, arm, origin, grip):
    """Solve three TCP and two transverse RCM constraints with straight wrists."""
    target = origin + arm["tcp_from_first_row_m"]

    def joints(x):
        return np.r_[arm["shoulder_pan_rad"], x, arm["insertion_m"], 0, 0, 0, grip]

    def residual(x):
        pose, _, transverse, _ = chain.linear(joints(x))
        return np.r_[pose[:3, 3] - target, transverse]

    solution = root(residual, arm["ur2_to_6_seed_rad"])
    q = joints(solution.x)
    if not chain.within(q) or np.linalg.norm(solution.fun) > 1e-8:
        raise ValueError("No valid unloaded TCP/RCM solution")
    return q


def configure(bench):
    """Use this instance's own copy of the mechanical specs, before any IK."""
    if bench.mounting != INSTALLED:
        raise ValueError("The upright fixture requires the installed arm layout")
    bench.fixture = yaml.safe_load(
        (ROOT / "configs/upright.yaml").read_text(encoding="utf-8")
    )
    for side, spec in bench.arm_specs.items():
        spec["scene_port_m"] = list(bench.fixture["arms"][side]["port_m"])


def bind_ports(bench, model):
    # Set fixed world sites once, before creating MjData or the controller.
    for side, spec in bench.arm_specs.items():
        model.site(side + "port").pos[:] = spec["scene_port_m"]
    return model


def loaded(chain, arm, goal, grip, driving):
    """Preserve the grasp frame, solve eight free joints about a fixed port."""
    pan = arm["shoulder_pan_rad"]
    slide = arm["insertion_m"]
    # Use nominal branch guesses. Jaw contact is checked in the free-body model.
    wrist = [np.copysign(1.8, pan), -1.1, 0.0] if driving else [0.0, 1.1, 0.0]
    seed = np.r_[arm["ur2_to_6_seed_rad"], wrist]

    def joints(x):
        return np.r_[pan, x[:5], slide, x[5:], grip]

    def residual(x):
        pose, _, transverse, _ = chain.linear(joints(x))
        return np.r_[error(goal, pose) * [100, 100, 100, 1, 1, 1], 100 * transverse]

    solution = root(residual, seed, tol=1e-11)
    q = joints(solution.x)
    if not chain.within(q) or np.linalg.norm(solution.fun) > 1e-7:
        raise ValueError("Invalid upright preload")
    return q


class UprightBench(Backend):
    def __init__(self, config=CONFIGS[INSTALLED]):
        super().__init__(config)

    def load_model(self, path):
        configure(self)
        return bind_ports(self, super().load_model(path))

    def reset(self):
        origin = rows()[0]
        q = np.stack(
            [
                unloaded(
                    Chain(spec),
                    self.fixture["arms"][side],
                    origin,
                    self.fixture["grip_rad"],
                )
                for side, spec in self.arm_specs.items()
            ]
        )
        mj.mj_resetData(self.m, self.d)
        self.set(q)
        gap, pair = self.distance()
        if not self.valid(q) or gap < self.cfg["margin_m"]:
            raise ValueError(f"Unsafe upright reset ({pair}, {gap:.6f} m)")
