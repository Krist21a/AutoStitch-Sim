import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from evaluation.identification import trial
from perception.interaction import Degenerate, align_normals, identify
from perception.stereo import Stereo, TrackingLost
from simulation.needle import geometry, settings
from simulation.sources import CAM, asset


def test_perturbations_and_occlusion():
    rng = np.random.default_rng(260909)
    stereo = Stereo(np.loadtxt(asset(CAM), delimiter=","), geometry()[2])
    for _ in range(25):
        r = Rotation.from_rotvec(rng.uniform(-0.3, 0.3, 3)).as_matrix()
        pts = (
            stereo.model @ r.T + settings()["center_m"] + rng.uniform(-0.003, 0.003, 3)
        )
        uv = stereo.project(pts)
        np.testing.assert_allclose(stereo.solve(uv).xyz, pts, atol=1e-8)
        uv += rng.normal(0, 0.15, uv.shape)
        uv[:, 0] = np.nan
        uv[1, 2] += 40
        obs = stereo.solve(uv)
        assert set(obs.used) == {1, 3, 4}
        assert np.linalg.norm(obs.xyz[0] - pts[0]) < 0.0005
        uv[:, 2] = np.nan
        uv[1, 3] = np.nan
        with pytest.raises(TrackingLost):
            stereo.solve(uv)
    with pytest.raises(TrackingLost):
        stereo.observe([np.zeros((100, 100, 3))] * 2)
    with pytest.raises(TrackingLost):
        stereo.observe([np.zeros((960, 1080, 3), np.uint8)] * 2)


def test_interactive_calibration_exact_and_degenerate():
    assert trial(260909, 0, 0.0)["joint"]["p95_mm"] < 1e-6
    axes = np.tile([0.0, 0.0, 1.0], (6, 1))
    with pytest.raises(Degenerate):
        align_normals(axes, axes)
    with pytest.raises(Degenerate):
        identify(
            np.eye(3),
            np.eye(3),
            axes,
            np.tile(np.eye(3), (6, 1, 1)),
            np.arange(12).reshape(6, 2),
        )


def test_exposure_gate():
    from dataclasses import replace

    from perception.frame import Exposure

    frame = Exposure((np.zeros((5, 5, 3), np.uint8),) * 2, 0.99, 0.991, 3)
    assert frame.validate(1.0, 2, True) is frame.rgb
    with pytest.raises(TrackingLost):
        frame.validate(1.0, 3, True)
    with pytest.raises(TrackingLost):
        frame.validate(1.0, 2, False)
    with pytest.raises(TrackingLost):
        frame.validate(1.1, 2, True)
    with pytest.raises(TrackingLost):
        replace(frame, left_s=0.97).validate(1.0, 2, True)
    with pytest.raises(TrackingLost):
        replace(frame, left_s=np.nan).validate(1.0, 2, True)
    with pytest.raises(TrackingLost):
        replace(frame, source="unknown").validate(1.0, 2, True)
