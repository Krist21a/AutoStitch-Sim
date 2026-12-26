import numpy as np
import pytest
import yaml

from simulation.needle import geometry, settings
from simulation.sources import ROOT
from teleoperation.stitch import arc_plan, progress_gain


def test_circle_and_infeasible():
    cfg = settings()
    origin = np.asarray(cfg["center_m"]) + [0.0, 0.0, cfg["lift_m"]]
    sheets = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
    args = yaml.safe_load((ROOT / "configs/stitch.yaml").read_text())
    markers = geometry()[2]
    sites, angle = arc_plan(origin, markers, sheets, args)
    assert np.allclose(
        np.linalg.norm(sites - origin, axis=1), np.linalg.norm(markers[0])
    )
    assert np.allclose(sites[:, 1], sheets["planes_y"])
    assert np.pi < angle < 1.5 * np.pi
    assert progress_gain(0, 0, args) == 1
    assert 0 < progress_gain(0.0002, 0.002, args) < 1
    assert progress_gain(0.002, 0, args) == 0
    with pytest.raises(ValueError):
        arc_plan(origin, markers, sheets, dict(args, handover_angle=0.1))
    with pytest.raises(ValueError):
        arc_plan(origin, markers, dict(sheets, planes_y=[-0.551, -0.552]), args)
    with pytest.raises(ValueError):
        arc_plan(origin, markers, dict(sheets, center_xz=[0, 0]), args)
