import numpy as np
import pytest

from evaluation.scope import project
from simulation.closure import (
    NY,
    SLOT,
    basis,
    holes_from_run,
    material_x,
    route,
    step_lips,
)
from simulation.filament import contact, nearest
from simulation.sources import CAM, asset
from simulation.tie import DT, N, RADIUS, Tie
from simulation.tie_view import eye_matrix


def test_overlapping_skew_capsules_and_momentum():
    # The closest points are in the segment interiors. Endpoints are far apart.
    p = 0.001 * np.array([[-1.0, 0, 0], [1.0, 0, 0], [0.0, -1, 0.1], [0.0, 1, 0.1]])
    before = p.mean(axis=0)
    pair = np.array([[0, 2]])
    assert nearest(p, 0, 2)[5] == pytest.approx(0.0001)
    hits = contact(p, p.copy(), np.ones(4), pair, 1, 2 * RADIUS, 0.4)
    assert hits == 1
    np.testing.assert_allclose(p.mean(axis=0), before, atol=1.0e-15)
    assert nearest(p, 0, 2)[5] == pytest.approx(2 * RADIUS)
    p[2:] = p[:2] + [0.001, 0, 0.0002]
    assert nearest(p, 0, 2)[5] == pytest.approx(0.0002)


def test_lip_deformation_is_invertible_and_gradient_is_virtual_work():
    b = Tie(holes_from_run())
    b.u[:] = (np.diff(b.lip).ravel() - SLOT) * 0.3
    for i, (l, r) in enumerate(b.lip):
        for x in np.linspace(-0.034, 0.034, 53):
            y = x + b.u[i] * basis(x, l, r)
            assert material_x(y, l, r, b.u[i]) == pytest.approx(x, abs=2.0e-14)
    grad = np.zeros_like(b.u)

    def length(u, g):
        return route(b.h, b.lip, u, b.port, g)

    length(b.u, grad)
    e = np.eye(NY) * 1.0e-8
    for du, derivative in zip(e, grad, strict=True):
        central = (length(b.u + du, b.v) - length(b.u - du, b.v)) / 2.0e-8
        assert central == pytest.approx(derivative, abs=1.0e-8)


def test_release_does_not_lock_the_pad():
    b = Tie(holes_from_run())
    original = b.gap()
    zeros = np.zeros(NY)
    grad = zeros.copy()
    route(b.h, b.lip, b.u, b.port, grad)
    for _ in range(5000):
        step_lips(b.lip, b.u, b.v, DT, grad, 0.003, zeros)
    assert np.all(b.gap() < original * 0.2)
    assert np.all(b.gap() >= SLOT - 1.0e-10)
    for _ in range(7000):
        step_lips(b.lip, b.u, b.v, DT, grad, 0.0, zeros)
    assert np.all(b.gap() > 0.99 * original)


def test_material_exchange_and_free_ends():
    b = Tie(holes_from_run())
    initial = b.gap()
    distance, _, _ = b.advance(4000)
    assert distance >= 2 * RADIUS
    assert abs(b.balance()) < 1.0e-12
    assert np.all(b.gap() < initial)
    assert np.all(b.w[[b.n[0], N + b.n[1]]] == 0.0)
    assert np.any(b.stat[3:5] != 0.0)


def test_both_eyes_use_the_scene_axes():
    pts = holes_from_run()
    for row in np.loadtxt(asset(CAM), delimiter=","):
        w, h, fov = row[:3]
        view = eye_matrix(row)
        eye = pts @ view[:3, :3].T + view[:3, 3]
        screen = eye[:, :2] * [-1, 1] / eye[:, 2, None]
        pixels = (row[:2] - 1) / 2 + screen * max(w, h) / (2 * np.tan(0.5 * fov))
        np.testing.assert_allclose(pixels, project(row, pts), atol=1.0e-8, rtol=0)


def test_contact_at_zero_separation_preserves_previous_side():
    p = 0.001 * np.array([[-1.0, 0, 0], [1.0, 0, 0], [0.0, -1, 0], [0.0, 1, 0]])
    old = p.copy()
    old[:2, 2] = 0.0001
    pair = np.array([[0, 2]])
    with pytest.raises(ValueError, match="coincident"):
        contact(p, p.copy(), np.ones(4), pair, 1, 2 * RADIUS, 0.3)
    contact(p, old, np.ones(4), pair, 1, 2 * RADIUS, 0.3)
    assert p[0, 2] > p[2, 2]
    assert nearest(p, 0, 2)[5] == pytest.approx(2 * RADIUS)


def test_on_fault_retain_last_valid_state(monkeypatch):
    b = Tie(holes_from_run())
    before = b.p.copy()

    def overlap(steps):
        b.p[0] = 0
        b.ticks += steps
        return 0.0, 0.0, 0

    monkeypatch.setattr(b, "advance", overlap)
    with pytest.raises(ValueError, match="intersects"):
        b.checked_advance(200)
    np.testing.assert_equal(b.p, before)
    assert b.ticks == 0
