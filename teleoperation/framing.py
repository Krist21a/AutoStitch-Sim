"""Hold-to-move target for bringing both instruments into the fixed stereo view."""

import numpy as np

from kinematics.chain import Chain, error, exp
from simulation.sources import camera_rows


def preparation_poses(b):
    """Nominal viewing pose in the scene, computed once on reset."""
    eyes = camera_rows()[:, 3:].reshape(2, 3, 4)
    center = eyes[:, :, 3].mean(axis=0)
    # The calibration uses +Z forward and +X towards image left.
    view = eyes[0, :, :3]
    q = b.observe()
    result = []
    # Preserve the approach vector of each instrument. Roll its jaws towards
    # the image plane without changing the opening or swapping hands.
    for k, (spec, site) in enumerate(zip(b.arm_specs.values(), b.sites, strict=True)):
        x = 0.018 if site else -0.018
        pose = np.eye(4)
        pose[:3, 3] = center + view @ np.array([x, 0, 0.09])
        r = Chain(spec).state(q[k])[0][:3, :3]
        axis = r[:, 2]
        normal = np.cross(axis, pose[:3, 3] - center)
        if np.dot(normal, r[:, 1]) < 0:
            normal = -normal
        angle = np.arctan2(
            np.dot(axis, np.cross(r[:, 1], normal)), np.dot(r[:, 1], normal)
        )
        pose[:3, :3] = exp(axis * np.clip(angle, -0.90, 0.90)) @ r
        result.append(pose)
    return np.stack(result)


def approach(goals, poses, speed):
    """Bounded world velocities, with no joint targets or trajectory playback."""
    delta = np.stack([error(g, t) for g, t in zip(goals, poses, strict=True)])
    distances = np.linalg.norm(delta[:, :3], axis=1)
    angles = np.linalg.norm(delta[:, 3:], axis=1)
    arrived = distances.max() < 0.00002 and angles.max() < 0.001
    for part, mag, limit, gain in (
        (delta[:, :3], distances, 0.003, 4.0),
        (delta[:, 3:], angles, 0.055, 2.0),
    ):
        part *= np.minimum(gain, limit * speed / np.maximum(mag, 1e-12))[:, None]
    return delta, arrived
