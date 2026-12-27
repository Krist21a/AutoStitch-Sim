"""3D deformation, load transfer and failure handling on the portable bench."""

import mujoco as mj
import numpy as np
import pytest

from evaluation.flex_audit import sample
from simulation.closure import ground, holes_from_run
from simulation.flex_tie import FlexTie, channel
from simulation.flexpad import FlexPad
from simulation.mounts import CONFIGS, INSTALLED
from simulation.suture import LeftDriveBench, PadBench
from simulation.tie import RADIUS, N
from simulation.wound import surface


def test_flexcomp_loaded_volume_and_rebound():
    b = FlexPad()
    assert b.m.nflex == 2
    assert np.all(b.m.flex_dim == 3)
    assert b.m.nflexelem > 0 and b.m.nv == 3 * len(b.free)
    assert np.all(b.m.flex_elemnum > 0)
    ref = surface()[0].copy()
    point = np.array([[-0.008, b.y0, 0.610]])
    mapping = b.map(point)
    f = np.array([[0.0001, 0.00005, -0.0005]])
    b.advance(mapping, f, 0.12)
    displacement = b.displacement(mapping)[0]
    assert displacement[2] < -1e-5
    assert np.linalg.norm(displacement[:2]) > 1e-6
    assert np.linalg.norm(b.disp[:, :, :, 1]) > 1e-6
    assert b.min_volume > 0 and b.min_gap > 0
    assert np.all(b.disp[:, :, -1] == 0)
    assert np.all(b.disp[:, (0, -1)] == 0)
    mj.mj_forward(b.m, b.d)
    np.testing.assert_allclose(b.nodes.reshape(-1, 3), b.d.flexvert_xpos, atol=1e-12)
    assert not np.array_equal(b.grid, ref)
    tested = sample(b.rest, b.delta[None], ref, point)
    np.testing.assert_allclose(tested, ground(b.grid, *point[0, :2]), atol=1e-10)
    b.advance(mapping, f * 0, 1.0)
    assert abs(b.displacement(mapping)[0, 2]) < abs(displacement[2]) * 0.1
    np.testing.assert_array_equal(surface()[0], ref)


@pytest.mark.parametrize("kind", [PadBench, LeftDriveBench])
def test_flexible_reset_keeps_ports_and_real_grasp(kind):
    b = kind(CONFIGS[INSTALLED], layout="upright", pad="flex")
    ports = np.stack([b.d.site(s + "port").xpos for s in "LR"])
    q = b.observe()
    skin = b.m.skin_vert.copy()
    x = b.pad.soft
    x.advance(
        x.map(np.array([[-0.008, x.y0, 0.61]])), np.array([[0.0, 0.0, -0.0005]]), 0.04
    )
    b.skin.update(x)
    assert b.thread.g is x.grid and np.max(abs(b.m.skin_vert - skin)) > 1e-5
    b.reset()
    np.testing.assert_array_equal(b.observe(), q)
    np.testing.assert_array_equal(b.m.skin_vert, skin)
    np.testing.assert_array_equal([b.d.site(s + "port").xpos for s in "LR"], ports)
    assert b.contacts[b.driver] and not b.contacts[1 - b.driver]
    assert b.pad.soft.steps == 0
    assert b.distance()[0] >= b.cfg["margin_m"]


def test_port_work_in_xyz():
    b = FlexTie(holes_from_run())
    _, traction = channel(b.port, b.collars)
    np.testing.assert_allclose(traction.sum(axis=0), 0, atol=1e-12)
    rng = np.random.default_rng(12)
    for _ in range(6):
        delta = rng.normal(size=b.h.shape)
        moves = [
            channel(b.port + s * delta, b.collars + s * delta)[0] for s in (-1e-8, 1e-8)
        ]
        assert (moves[1] - moves[0]) / 2e-8 == pytest.approx(
            -np.sum(traction * delta), abs=1e-7
        )


def test_flex_port_transfer_and_safe_rollback(monkeypatch):
    b = FlexTie(holes_from_run())
    start = b.gap()
    d, _, _ = b.checked_advance(1200)
    assert d >= 2 * RADIUS and b.least_skin >= 0
    assert abs(b.balance()) < 1e-12
    assert np.any(b.gap() < start) and np.any(b.port != b.h)
    assert np.all(b.u == 0)
    assert b.w[0] == b.w[N] == 0
    original = b.advance
    old = [a.copy() for a in (b.p, b.port, b.soft.nodes, b.soft.d.qpos, b.grid)]
    at = b.ticks

    def fault(steps):
        original(steps)
        raise ValueError("contact veto")

    monkeypatch.setattr(b, "advance", fault)
    with pytest.raises(ValueError, match="contact veto"):
        b.checked_advance(b.interval)
    for saved, now in zip(
        old, (b.p, b.port, b.soft.nodes, b.soft.d.qpos, b.grid), strict=True
    ):
        np.testing.assert_allclose(now, saved, atol=1e-12, rtol=0)
    assert b.ticks == at


def test_split_contact_step_matches_batch():
    a, b = [FlexTie(holes_from_run()) for _ in range(2)]
    a.advance(200)
    b.advance(173)
    b.advance(27)
    for name in ("port", "p", "n", "stat", "load"):
        np.testing.assert_allclose(
            getattr(a, name), getattr(b, name), rtol=0, atol=1e-11
        )


def test_pinned_bridge_takes_a_taut_path_around_an_obstacle():
    from simulation.tie import skin_gap, support_bridges
    from simulation.wound import STEP, XY

    # A narrow ridge intersects two taut, straight test spans.
    grid = np.full_like(surface()[0], 0.609)
    x = round(-XY[0] / STEP)
    grid[x - 2 : x + 3] = 0.6102
    m = 14
    points = np.zeros((2 * N + 2 * (m + 1), 3))
    spans = points[2 * N :].reshape(2, m + 1, 3)
    spans[:, :, 0] = np.linspace(-0.004, 0.004, m + 1)
    spans[:, :, 1] = np.array([[-0.522], [-0.525]])
    spans[:, :, 2] = 0.610
    anchors = spans[:, [0, -1]].copy()
    edges = np.r_[2 * N : 2 * N + m, 2 * N + m + 1 : 2 * N + 2 * m + 1]
    assert skin_gap(points, edges, grid) < 0
    assert support_bridges(points, grid) > 0
    assert skin_gap(points, edges, grid) >= 0
    np.testing.assert_array_equal(spans[:, [0, -1]], anchors)
    assert np.max(np.diff(spans[:, :, 2], n=2, axis=1)) < 1e-12
    # A deflected, tensioned string exerts a downward reaction at the crest.
    tangents = np.diff(spans[0], axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    assert np.diff(tangents[:, 2]).min() < 0
