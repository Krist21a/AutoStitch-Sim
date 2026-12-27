"""Regression tests for the corrected fixture, native eyes and material contacts."""

import numpy as np
import pytest

from evaluation.run import actual
from evaluation.scope import project
from evaluation.suture_audit import nominal
from evaluation.thread_audit import gaps
from kinematics.chain import Chain
from simulation.closure import validate_holes
from simulation.filament import nearest
from simulation.mounts import CONFIGS, INSTALLED, REFERENCE, layout
from simulation.pad_plan import START, needle_at
from simulation.running_thread import RADIUS, REEL_LENGTH, SKIN, floor, tools
from simulation.sources import CAM, asset, baseline
from simulation.suture import LeftDriveBench, PadBench
from simulation.tie import Tie
from simulation.visibility import JawVisibility
from simulation.wound import height, rows, surface
from teleoperation.suture import RunningSuture


@pytest.mark.parametrize("kind,driver", [(PadBench, 1), (LeftDriveBench, 0)])
def test_installed(kind, driver):
    ref = baseline()["arms"]
    b = kind(CONFIGS[INSTALLED])
    ctrl = RunningSuture(b)
    assert b.sites == (1, 0) and b.entry == 1 - driver
    assert b.contacts.tolist() == [not driver, bool(driver)]
    assert [a[0] for a in ctrl.arcs.values()] == [
        driver,
        1 - driver,
        1 - driver,
        driver,
    ] * 3
    assert np.linalg.det(needle_at(b.rows[0], START, b.entry)[:3, :3]) == pytest.approx(
        1.0
    )
    assert b.home.shape == (2, 11)
    assert b.distance()[0] > 0.001
    for k, side in enumerate("LR"):
        spec = b.arm_specs[side]
        assert spec["model"] == ref[side]["model"] == ("ur5", "ur5e")[k]
        assert b.d.body(side + "base").xpos[0] == pytest.approx((0.3, -0.3)[k])
        assert spec["scene_port_m"] == ref["RL"[k]]["scene_port_m"]
        np.testing.assert_equal(
            spec["scene_fixed_links"][1:], ref[side]["scene_fixed_links"][1:]
        )
        t, gap = actual(b, k)
        np.testing.assert_allclose(Chain(spec).state(b.observe()[k])[0], t, atol=1e-8)
        assert gap < 1e-7
    assert layout(REFERENCE)[0] == ref
    points = JawVisibility(b).points(b).reshape(2, 2, 3).mean(axis=1)
    for matrix in np.loadtxt(asset(CAM), delimiter=","):
        uv = project(matrix, points)
        assert uv[0, 0] < uv[1, 0]
    before = b.line.copy()
    for _ in range(10):
        ctrl.update({70}, 0, 2)
    assert not ctrl.fault and ctrl.pending
    assert 0 < b.thread.available < REEL_LENGTH
    assert b.thread.stats[4:8].min() >= 0
    assert np.linalg.norm(b.line[-1] - b.pad.last[1]) < 1e-9
    assert b.pad.tension > 0 and np.linalg.norm(b.pad.load[:3]) > 0
    b.reset()
    np.testing.assert_allclose(b.line, before, atol=1e-12)


def test_floor_reacts_between_endpoints():
    g = surface()[0]
    x, y = rows()[0, :2]
    p = np.array([[x - 0.014, y, 0], [x + 0.014, y, 0]])
    p[:, 2] = height(p[:, :2]) + SKIN
    edge = np.array([0])
    assert gaps(p, edge, g)[0] < 0
    for _ in range(5):
        hits, _ = floor(p, p.copy(), np.ones(2), edge, g, False)
    assert gaps(p, edge, g)[0] > 0


def test_moving_instrument_separates_thread_and_drags_it():
    p = np.array(
        [[-0.001, 0, 0.00025], [0.001, 0, 0.00025], [0, -0.001, 0], [0, 0.001, 0]]
    )
    old = p.copy()
    old[2:, 1] -= 0.0001
    w = np.array([1.0, 1.0, 0.0, 0.0])
    stats = np.zeros(10)
    tools(p, old, w, np.array([0]), 2, np.array([0.0002]), -1, False, stats)
    assert stats[2] == 1
    assert nearest(p, 0, 2)[5] == pytest.approx(0.0002 + SKIN)
    assert p[:2, 1].min() > 0
    np.testing.assert_equal(p[2:, 2], 0)


@pytest.mark.parametrize("entry", [0, 1])
def test_same_channels_feed_tie_in_order(entry):
    pts = np.vstack([nominal(o, entry) for o in rows()])
    with pytest.raises(ValueError):
        validate_holes(pts, 1 - entry)
    b = Tie(validate_holes(pts, entry))
    assert RADIUS == 0.000155
    b.checked_advance(200)
    np.testing.assert_equal(b.h, pts)
    assert abs(b.balance()) < 1e-12
    assert 0 < b.reserve() < REEL_LENGTH


def test_review_phase_names_preserve_verbs():
    from evaluation.suture_movie import LABELS
    from evaluation.suture_setup import opposite_role

    assert opposite_role("Receive L") == "Receive R"
    assert opposite_role("Return R") == "Return L"
    assert opposite_role("Aim return") == "Aim return"
    assert all(opposite_role(opposite_role(key)) == key for key in LABELS)
