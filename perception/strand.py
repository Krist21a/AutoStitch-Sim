"""Stopped RGB line observations in the known bench frame."""

import numpy as np

from .stereo import TrackingLost


def line_fit(images, stereo, center, tangent, radius=0.003):
    """Back-project dark navy centre lines, regularised by the sewing plane.

    The needle can occlude one eye. Only use the visible cross-track component
    in that case. No depth, segmentation, simulator points or contact queries.
    """
    t = tangent / np.linalg.norm(tangent)
    mid = stereo.project(np.array([center, center + t * radius]))
    planes = []
    for rgb, px, projection in zip(images, mid, stereo.P, strict=True):
        x, y = np.rint(px[0]).astype(int)
        chip = rgb[max(0, y - 50) : y + 51, max(0, x - 50) : x + 51]
        r, g, b = chip.astype(float).transpose(2, 0, 1)
        v, u = np.nonzero((b > 2.4 * r) & (b > 1.7 * g) & (b > 22) & (b < 128))
        points = np.column_stack((u + max(0, x - 50), v + max(0, y - 50)))
        axis = px[1] - px[0]
        length = np.linalg.norm(axis)
        if length < 3:
            continue
        axis /= length
        across = np.array([-axis[1], axis[0]])
        d = points - px[0]
        mask = (abs(d @ axis) < length) & (abs(d @ across) < 8.0)
        d = d[mask]
        if len(d) < 10 or np.ptp(d @ axis) < 6:
            continue
        intercept = np.median(d @ across)
        d = d[abs(d @ across - intercept) < 3.0]
        if len(d) < 10 or np.ptp(d @ axis) < 6:
            continue
        slope, offset = np.polyfit(d @ axis, d @ across, 1)
        if abs(slope) > 0.4:
            continue
        normal = across - axis * slope
        line = np.r_[normal, -normal @ px[0] - offset]
        plane = line @ projection
        planes.append(plane / np.linalg.norm(plane[:3]))
    if not planes:
        raise TrackingLost("No exposed strand in the capture region")
    A = np.asarray(planes)
    # Pose prior prevents near-parallel viewing planes from producing an
    # arbitrarily large insertion correction. Translation along t is unobservable.
    delta = np.linalg.lstsq(
        np.vstack((A[:, :3], t, 0.14 * np.eye(3))),
        np.r_[-A @ np.r_[center, 1.0], 0.0, np.zeros(3)],
        rcond=None,
    )[0]
    if np.linalg.norm(delta) > 0.001:
        raise TrackingLost("Filament outside jaw capture envelope")
    return center + delta, len(planes)
