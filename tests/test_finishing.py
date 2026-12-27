"""Local mechanics and handover invariants. No scene archives or real devices."""

import numpy as np
import pytest

from simulation.continuation import transport
from simulation.running_thread import RADIUS
from simulation.thread_contact import box_distance, boxes, lining


def test_segment_face_and_corner_distance():
    size = np.array([0.5, 2.0, 0.8])
    a = np.array([0.6, 0.0, -3.0])
    b = np.array([0.6, 0.0, 3.0])
    t, v, d = box_distance(a, b, size)
    assert 0 < t < 1
    assert d == pytest.approx(0.1)
    assert np.allclose(v, [0.1, 0, 0], atol=0.0001)
    a = np.array([0.8, 2.4, 0.0])
    assert box_distance(a, a, size)[2] == pytest.approx(0.5)


def jaw_pair(gap):
    size = np.array([0.00052, 0.00235, 0.00078])
    frames = np.zeros((4, 4, 3))
    frames[:, 1:] = np.eye(3)
    frames[:, 0, 0] = np.tile([-1.0, 1.0], 2) * (gap / 2 + size[0])
    frames[2:, 0, 2] = 0.01
    return frames, size


def friction_trial(gap, mu):
    frames, size = jaw_pair(gap)
    prev = frames.copy()
    prev[:, 0, 1] -= 0.00003
    p = np.zeros((1, 3))
    sensed = np.zeros((2, 5))
    lining(
        p,
        p.copy(),
        np.ones(1),
        1,
        frames,
        prev,
        size,
        0.0001,
        55.0,
        mu,
        120.0,
        np.zeros((2, 1, 3)),
        sensed,
    )
    return p[0, 1], sensed[0]


def test_grasp_requires_squeeze_and_friction_has_finite_capacity():
    assert friction_trial(0.001, 0.8)[0] == 0.0
    assert friction_trial(0.00042, 0.0)[0] == 0.0
    dy, data = friction_trial(0.00042, 0.2)
    assert 0 < dy < 0.00003 and data[:2].min() > 0
    assert -data[3] == pytest.approx(0.2 * sum(data[:2]))
    assert friction_trial(0.00042, 0.95)[0] > dy


def test_two_leaf_broad_phase_does_not_excuse_a_rigid_overlap():
    frames, size = jaw_pair(2 * RADIUS - 0.000005)
    p = np.array([[0.0, 0.0, -0.002], [0.0, 0.0, 0.002]])
    assert boxes(p, np.ones(2), np.array([0]), 2, frames, size, True) < 0


def test_conservative_flux_preserves_material_beyond_contact():
    p = np.zeros((16, 3))
    p[:, 0] = np.arange(16) * 0.001
    rest = np.tile([0.001, 0.001, 0.001, 0.0], 4)
    bounds = np.array([[0, 3], [4, 7], [8, 11], [12, 15]])
    path = np.ones(3) * 0.012
    sticking = np.zeros(16, dtype=bool)
    sticking[1] = True
    sticking[14] = True
    before = rest.sum() + path.sum()
    for _ in range(50):
        transport(
            p,
            rest,
            bounds,
            path,
            np.ones(3) * 0.0128,
            0.16,
            0.0003,
            5.0,
            0.0005,
            sticking,
        )
    assert rest[0] == 0.001 and rest[14] == 0.001
    assert rest[2] < 0.001 and rest[12] < 0.001
    assert abs(rest.sum() + path.sum() - before) < 1.0e-14


def test_failed_punctures_cannot_trigger_fresh_filament():
    from types import SimpleNamespace

    from simulation.continuation import Continuation

    b = SimpleNamespace(
        finishing=True, pad=SimpleNamespace(fault="missed"), thread=None
    )
    with pytest.raises(ValueError, match="complete three-pass"):
        Continuation(b)


def test_blank_pair_stops_line_acquisition():
    from perception.stereo import Stereo, TrackingLost
    from perception.strand import line_fit
    from simulation.sources import camera_rows

    stereo = Stereo(camera_rows(), np.zeros((5, 3)))
    frame = np.zeros((960, 1080, 3), np.uint8)
    with pytest.raises(TrackingLost):
        line_fit(
            (frame, frame),
            stereo,
            np.array([0.008, -0.514, 0.620]),
            np.array([0.0, 0.0, 1.0]),
        )


def test_real_pad_loading_patch_conserves_applied_force():
    from types import SimpleNamespace

    from simulation.continuation import Continuation
    from simulation.flexpad import FlexPad

    pad = FlexPad()
    mapping = pad.map(pad.rest[3, :2])
    pair, loads = Continuation.traction_patch(
        SimpleNamespace(mapping=mapping, soft=pad)
    )
    assert pair[0].shape[0] == len(loads) + 2
    assert np.allclose(pair[1].sum(axis=1), 1.0)
    assert abs(loads[:, 0].sum()) < 1.0e-12
    assert np.allclose(loads[:, 0].reshape(3, 2, 9).sum(axis=2), [-0.5, 0.5])


def test_hinge_contact_complementarity_never_uses_a_weld():
    from simulation.thread_contact import pinch_corner

    frames, size = jaw_pair(2 * RADIUS - 0.000005)
    # At two exactly parallel, impossible rigid planes the normal matrix
    # is singular. A normal sweep must not fabricate a feasible gap.
    p = np.array([[0.0, 0.0, -0.002], [0.0, 0.0, 0.002]])
    before = p.copy()
    pinch_corner(p, np.ones(2), np.array([0]), frames, size)
    assert np.array_equal(p, before)
    assert boxes(p, np.ones(2), np.array([0]), 2, frames, size, True) < 0


def test_elevated_bank_is_checked_above_old_screening_plane():
    from simulation.suture_contact import floor
    from simulation.wound import surface

    grid = np.full_like(surface()[0], 0.6113)
    p = np.array([[0.0, -0.52, 0.6114], [0.0009, -0.52, 0.6114]])
    edges = np.array([0])
    assert floor(p, p.copy(), np.ones(2), edges, grid, True, 0.6116)[1] < 0


def test_finite_compression_force_is_conservative_and_rejects_inversion():
    from simulation.bulk import bulk_force

    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.2, -0.1, 0.6]])
    cells = np.arange(4).reshape(1, 4)
    rest = np.ones(1)
    force = np.zeros_like(x)
    assert bulk_force(x, cells, rest, 2.0, force) > 0.0
    np.testing.assert_allclose(force.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, force).sum(axis=0), 0.0, atol=1e-12)
    for ij in np.ndindex(x.shape):
        d = np.zeros_like(x)
        d[ij] = 1e-6
        left = bulk_force(x - d, cells, rest, 2.0, np.zeros_like(x))
        right = bulk_force(x + d, cells, rest, 2.0, np.zeros_like(x))
        np.testing.assert_allclose(force[ij], (left - right) / 2e-6, atol=1e-9)
    with np.testing.assert_raises(ValueError):
        bulk_force(x[[0, 2, 1, 3]], cells, rest, 2.0, np.zeros_like(x))


def test_diagonal_jaw_edge_uses_shortest_axis_and_keeps_depth_veto():
    from simulation.thread_contact import boxes

    frames = np.tile(np.vstack((np.zeros(3), np.eye(3))), (4, 1, 1))
    frames[1:, 0] = 1.0
    w = np.ones(2)
    edges = np.array([0])
    size = np.full(3, 0.001)
    p = np.array([[0.0004, 0.0015, 0.0], [0.0015, 0.0004, 0.0]])
    initial = p.copy()
    boxes(p, w, edges, 2, frames, size, False)
    assert boxes(p, w, edges, 2, frames, size, True) > 0
    assert np.max(np.linalg.norm(p - initial, axis=1)) < 0.00024
    p[:] = 0.0
    with np.testing.assert_raises_regex(ValueError, "Excessive jaw correction"):
        boxes(p, w, edges, 2, frames, size, False)


def test_orbit_is_not_a_strand_wrap():
    from types import SimpleNamespace

    from evaluation.finish import winding

    frames = np.tile(np.vstack([np.zeros(3), np.eye(3)]), (4, 1, 1))
    frames[:, 0, 2] = -0.004
    points = np.zeros((41, 3))
    points[:, 0] = 0.003
    points[:, 1] = np.linspace(-0.005, 0.005, len(points))
    points[:, 2] = 0.002
    ctrl = SimpleNamespace(d=0, angle=2 * np.pi, fk=lambda: [np.eye(4)] * 2)
    m = SimpleNamespace(
        last=frames,
        thread=SimpleNamespace(spans=[(points, None, None)]),
        size=np.full(3, 0.0006),
    )
    sample = winding(m, ctrl)
    assert sample["tcp_rad"] == 2 * np.pi and sample["line_rad"] == 0.0
    a = np.linspace(0.0, 1.8 * np.pi, len(points))
    points[:, 0] = 0.003 * np.cos(a)
    points[:, 1] = 0.003 * np.sin(a)
    points[:, 2] = -0.004
    assert winding(m, ctrl)["line_rad"] == pytest.approx(1.8 * np.pi)


def prepare_opposition():
    from simulation.continuation import parameters
    from teleoperation.finish import Finish

    ctrl = Finish.__new__(Finish)
    ctrl.cfg = parameters()
    ctrl.phase = "Oppose"
    ctrl.r = 0
    ctrl.taut = 0
    ctrl.pull_begin = np.stack([np.eye(4), np.eye(4)])
    ctrl.goals = ctrl.pull_begin.copy()
    ctrl.grip = np.zeros(2)
    ctrl.bearing = np.zeros(2)
    ctrl.sensors = np.zeros((2, 5))
    return ctrl


def test_opposing_pull_stops_at_encoder_limit_despite_low_force():
    ctrl = prepare_opposition()
    q = np.zeros((2, 11))
    poses = ctrl.goals.copy()
    assert not ctrl.guided_command(poses, q, 2)[1]
    poses[1, 0, 3] = ctrl.cfg["orbit"]["oppose_m"] + 1e-6
    assert ctrl.guided_command(poses, q, 2)[1]


def test_opposing_pull_stops_on_dual_tactile_feedback():
    ctrl = prepare_opposition()
    q = np.zeros((2, 11))
    ctrl.sensors[0, 2] = ctrl.cfg["pull_n"]
    assert not any(ctrl.guided_command(ctrl.goals, q, 2)[1] for _ in range(10))
    ctrl.sensors[1, 2] = ctrl.cfg["pull_n"]
    assert not any(ctrl.guided_command(ctrl.goals, q, 2)[1] for _ in range(7))
    assert ctrl.guided_command(ctrl.goals, q, 2)[1]


def test_pair_check_includes_release_and_rejects_early_drift(tmp_path):
    import json

    from evaluation.finish_report import paired_prefix

    folders = [tmp_path / str(k) for k in [0, 4]]
    for k, p in zip((0, 4), folders, strict=True):
        p.mkdir()
        (p / "setup.json").write_text(
            json.dumps({"same_state": True, "handoff_sha": "a", "load_mN": k}),
            encoding="utf-8",
            newline="\n",
        )
        with (p / "steps.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for i in range(3):
                print(
                    json.dumps(
                        {
                            "command_phase": "Relax" if i else "Open",
                            "step": i,
                            "external_mN": k if i == 2 else 0,
                            "fault": "",
                        }
                    ),
                    file=f,
                )
    assert paired_prefix(*folders)["identical_cycles"] == 2
    p = folders[1] / "steps.jsonl"
    p.write_text(
        p.read_text(encoding="utf-8").replace("Relax", "Wind", 1),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="mismatch"):
        paired_prefix(*folders)


def test_guide_veto_includes_travel_while_decelerating():
    from evaluation.carriage import verify

    q = np.array([0.15399966782031652, 0.08])
    v = np.array(
        [[0.00008419974973207738, 0.0], [0.00001650260296140859, 0.0], [0.0, 0.0]]
    )
    # Measured speeds use the five original substeps per command.
    before = np.vstack((np.zeros(2), v[:-1]))
    ramp = np.cumsum(0.01 * (0.4 * before + 0.6 * v), axis=0)
    initial = q - ramp[0]
    report = verify(initial, initial + ramp, v, 0.1, 0.01, 0.002)
    assert not report["passed"] and report["max_mm"] > 154.0
    shifted = initial - 5.0e-6
    assert verify(shifted, shifted + ramp, v, 0.1, 0.01, 0.002)["passed"]


def test_continuous_slide_limits_leave_one_last_deceleration_ramp():
    from types import SimpleNamespace

    from teleoperation.suture import limit_carriage

    limits = np.tile([0.0, 0.2, 0.05], (22, 1))
    servo = SimpleNamespace(
        limit=limits, acc=np.full(22, 0.1), dt=0.01, b=SimpleNamespace(finishing=True)
    )
    limit_carriage(servo, 0)
    limit_carriage(servo, 0)
    assert np.allclose(servo.limit[6::11, :2], [0.005005, 0.153995])
    assert (limits[:, 1] == 0.2).all()


def test_passive_wrist_response_does_not_drive_against_contact():
    from teleoperation.finish import passive_relief

    force = np.array([0.0, -0.006, -0.006])
    count = 0
    for _ in range(9):
        v, count = passive_relief(force, count)
        assert not v.any()
    v, count = passive_relief(force, count)
    assert v @ force > 0 and np.linalg.norm(v) <= 0.00100000001
    v, count = passive_relief(0.7 * force, count)
    assert v @ force > 0
    v, count = passive_relief(0.4 * force, count)
    assert not v.any() and count == 0


def test_guide_veto_rejects_last_interpolated_substep():
    from types import SimpleNamespace

    from simulation.suture import PadBench

    class Bench(PadBench):
        def valid(self, q):
            return True

    b = Bench.__new__(Bench)
    b.entry = 0
    b.finishing = True
    b.m = SimpleNamespace(opt=SimpleNamespace(timestep=0.002))
    b.limits = np.ones((2, 11, 3))
    q = np.zeros((2, 11))
    q[:, 6] = 0.154
    u = np.zeros_like(q)
    assert not b.check_increment(q, u)
    u[1, 6] = 1.0e-6
    assert b.check_increment(q, u) == "carriage guide"
