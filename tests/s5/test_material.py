import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from simulation.sources import ROOT
from simulation.training import Training


def curve(angle):
    return np.r_[
        0.0,
        -0.524,
        0.631,
        np.roll(Rotation.from_euler("z", np.pi / 2 + angle).as_quat(), 1),
    ]


def test_directionality_and_rim():
    material = Training()
    for a in np.linspace(0.29, 0.25, 16):
        material.step(curve(a), 0.01)
    assert np.isnan(material.holes).all()
    material.reset()
    for a in np.linspace(0, 0.21, 60):
        material.step(curve(a), 0.01)
    assert 0 < material.peak[0] < material.cfg["puncture_n"]
    assert not material.y[:, [0, -1]].any()
    assert np.isnan(material.holes).all() and not material.threaded.any()
    material.reset()
    assert not material.peak.any()


def test_thread_crossings_and_substeps():
    rows = []
    for dt in (0.001, 0.0005):
        cfg = yaml.safe_load((ROOT / "configs/training.yaml").read_text())
        cfg["integration_dt"] = dt
        pad = Training(cfg)
        for a in np.linspace(0, 3.94, 420):
            pad.step(curve(a), 0.01)
            if a < 3:
                assert not pad.threaded.any()
        assert pad.threaded.all()
        assert np.isfinite(pad.holes).all()
        assert np.allclose(pad.peak, cfg["puncture_n"])
        assert 0 < pad.peak_deformation < 0.001
        assert np.min(pad.thread[1:, 2]) >= cfg["floor_z"] - 1e-10
        assert np.isfinite(pad.tension) and pad.tension < 0.02
        rows.append(pad)
    assert np.max(abs(rows[0].holes - rows[1].holes)) < 0.00005
    assert abs(rows[0].peak_deformation - rows[1].peak_deformation) < 0.00004
