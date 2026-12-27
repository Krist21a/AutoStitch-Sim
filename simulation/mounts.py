"""Physical mounting is independent of both operator hand and task role."""

import numpy as np

from .sources import baseline

REFERENCE = "scene_only"
INSTALLED = "ur5e_negative_x"
CONFIGS = {REFERENCE: "configs/bench.yaml", INSTALLED: "configs/installed.yaml"}


def layout(mode):
    """Keep each UR's own shoulder height, axes and wrist, fit to fixed stations."""
    arms = baseline()["arms"]
    if mode == REFERENCE:
        return arms, (0, 1)
    if mode != INSTALLED:
        raise ValueError(f"Unknown installation {mode}")
    # Only the station locations and the fixed openings belong to the table.
    # The original JSON remains immutable, including the source object names.
    stations = [
        (spec["scene_fixed_links"][0][0][3], spec["scene_port_m"])
        for spec in arms.values()
    ]
    sites = (1, 0)
    for spec, i in zip(arms.values(), sites, strict=True):
        x, port = stations[i]
        spec["scene_fixed_links"][0][0][3] = x
        spec["scene_port_m"] = port
    return arms, sites


def mount_seed(driver):
    # Rough elbow-out IK seeds for UR5 (+X) and UR5e (-X), in operator order.
    # These do not satisfy the ports; only the converged IK may initialize the model.
    return np.array(
        [
            [0.98, -2.5, 2.45, -0.78, 2.03, 3.18, 0.08, -1.0, 0.55, 0.00, 0.20],
            [
                1.05,
                -0.10,
                -2.0,
                1.65,
                -1.25,
                2.40,
                0.09,
                0.26 if driver else 2.46,
                -0.66 if driver else 0.68,
                0.17,
                0.20,
            ],
        ]
    )
