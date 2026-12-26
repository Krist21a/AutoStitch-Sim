"""A paired, stopped exposure in the simulation clock domain."""

from dataclasses import dataclass

import numpy as np

from .stereo import TrackingLost


@dataclass(frozen=True)
class Exposure:
    rgb: tuple
    left_s: float
    right_s: float
    sequence: int
    source: str = "two7-simulation"

    def validate(self, now, previous, stationary):
        # These are sandbox invalid-input checks, not hardware timing limits.
        if self.source != "two7-simulation":
            raise TrackingLost("unknown sensor source")
        if not stationary:
            raise TrackingLost("exposure during motion")
        if self.sequence <= previous:
            raise TrackingLost("replayed pair")
        times = np.asarray([self.left_s, self.right_s, now])
        if (
            not np.isfinite(times).all()
            or now < max(times[:2])
            or now - min(times[:2]) > 0.05
        ):
            raise TrackingLost("stale or invalid timestamp")
        if abs(self.left_s - self.right_s) > 0.002:
            raise TrackingLost("stereo skew")
        if len(self.rgb) != 2 or any(x.dtype != np.uint8 for x in self.rgb):
            raise TrackingLost("expected two RGB8 frames")
        return self.rgb


def capture(ctrl, pair):
    t = ctrl.b.d.time
    return Exposure(tuple(pair), t, t, ctrl.sequence + 1)
