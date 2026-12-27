"""Clone-only smoke checks and cross-checks on machines with the source package."""

import json
import numpy as np
import pytest

from evaluation.portable_review import verify as verify_review
from simulation.backend import init
from simulation.closure import validate_holes
from simulation.mounts import CONFIGS, INSTALLED
from simulation.needle import geometry
from simulation.portable import DIR, arrays, eyes, mechanism, verify
from simulation.sources import ROOT, baseline, camera_rows
from simulation.suture import PadBench
from simulation.wound import surface
from teleoperation.suture import RunningSuture


def test_offline_review():
    verify_review(ROOT / "review")


def test_exported_geometry_and_eyes():
    files = verify()["files"]
    assert len([n for n in files if n.endswith((".stl", ".obj"))]) == 120
    for name in ("installed.xml", "reference.xml"):
        np.testing.assert_allclose(eyes(DIR / name), camera_rows(), atol=1e-10, rtol=0)
    model = mechanism()
    assert not model["real_calibration"]
    source = baseline()["arms"]
    for side, spec in model["arms"].items():
        assert spec == {k: source[side][k] for k in spec}
    refs = (*geometry(), *surface(), init())
    packed = arrays("vertices", "faces", "markers", "surface", "wound", "reset_q")
    for orig, copy in zip(refs, packed, strict=True):
        assert orig.dtype == copy.dtype
        np.testing.assert_array_equal(orig, copy)
    validate_holes(arrays("right_holes")[0], entry=0)


def test_controller_can_reach_first_exposure():
    bench = PadBench(CONFIGS[INSTALLED])
    controller = RunningSuture(bench)
    assert bench.observe().shape == (2, 11)
    for _ in range(10):
        controller.update({70}, 0, 2)
    assert controller.pending and not controller.fault
    assert bench.contacts.tolist() == [False, True]
    assert bench.thread is not None


def test_incomplete_model_rejected(tmp_path):
    for name in ("installed.xml", "reference.xml"):
        (tmp_path / name).write_bytes((DIR / name).read_bytes())
    manifest = json.loads((DIR / "manifest.json").read_text())
    del manifest["files"]["workpiece.npz"]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="file list mismatch"):
        verify(tmp_path)
