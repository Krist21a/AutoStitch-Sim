"""Independent checks of the upright free-needle installation, for both drivers."""

import json

import numpy as np
import pytest

from evaluation.posture import measure
from evaluation.run import actual
from evaluation.suture_setup import Setup
from kinematics.chain import Chain
from simulation.mounts import CONFIGS, INSTALLED, layout
from simulation.pad_plan import START, grasp
from simulation.suture import LeftDriveBench, PadBench
from simulation.upright import UprightBench
from teleoperation.suture import RunningSuture


@pytest.mark.parametrize("kind,driver", [(PadBench, 1), (LeftDriveBench, 0)])
def test_loaded_fixture_and_reset(kind, driver, tmp_path):
    original = layout(INSTALLED)[0]
    reference = UprightBench()
    b = kind(CONFIGS[INSTALLED], layout="upright")
    ctrl = RunningSuture(b)
    home = b.observe()
    before = measure(b)
    assert b.driver == driver and b.entry == 1 - driver
    assert b.fixture == reference.fixture
    assert b.arm_specs == reference.arm_specs
    assert b.valid(home) and b.distance()[0] >= b.cfg["margin_m"]
    assert b.contacts.tolist() == [driver == 0, driver == 1]
    assert before["L"]["shoulder_axis"][0] > 0.8
    assert before["R"]["shoulder_axis"][0] < -0.8
    for k, side in enumerate("LR"):
        model = Chain(b.arm_specs[side])
        t, rcm = actual(b, k)
        assert rcm < 0.0001
        np.testing.assert_allclose(model.state(home[k])[0], t, atol=1e-8)
        np.testing.assert_allclose(before[side]["port_mm"], 1000 * model.port)
        if k == driver:
            expected = grasp(
                b.entry,
                b.experiment["preload"][:3, 3],
                START,
                b.entry,
                profile=b.fixture["suture"],
            )
            np.testing.assert_allclose(t, expected, atol=1e-8)
    for _ in range(10):
        assert not ctrl.update({ord("F")}, 0, 2)
        assert b.contacts.tolist() == [driver == 0, driver == 1]
        assert not b.needle.rest and b.thread.stats[4:8].min() >= 0
    assert ctrl.pending and not ctrl.fault
    b.reset()
    ctrl.reset()
    np.testing.assert_array_equal(b.observe(), home)
    assert b.contacts.tolist() == [driver == 0, driver == 1]
    assert layout(INSTALLED)[0] == original

    record = dict(
        driver="LR"[driver],
        mounting=INSTALLED,
        layout=b.layout,
        fixture=b.fixture,
        ports_m=[a["scene_port_m"] for a in b.arm_specs.values()],
    )
    path = tmp_path / "setup.json"
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    setup = Setup(tmp_path)
    assert setup.driver == driver and setup.layout == "upright"
    record["ports_m"][0] = [0, 0, 0]
    path.write_text(json.dumps(record), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="ports"):
        Setup(tmp_path)
