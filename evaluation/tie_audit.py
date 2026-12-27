"""Re-sample exposed segments after solving. Keep failed attempts visible."""

import argparse
import json
from pathlib import Path
import numpy as np
from numba import njit
from simulation.closure import ground, local, material_x
from simulation.filament import nearest
from simulation.tie import DT, N, RADIUS, DROP, PULL
from simulation.wound import surface
from simulation.sources import sha, SCENE, input_sha


@njit(cache=True)
def clearances(p, n, grid, lip, u, y0):
    # Exhaust all non-neighbour pairs, including the stiff exposed bridges.
    parts = len(p) // 2 - N - 1
    edges = np.empty(n.sum() + 2 * parts, np.int64)
    first = 0
    for k in range(4):
        count = n[k] if k < 2 else parts
        offset = k * N if k < 2 else 2 * N + (k - 2) * (parts + 1)
        for j in range(count):
            edges[first] = offset + j
            first += 1
    pair = 1.0
    skin = 1.0
    samples = 0
    for a in range(len(edges)):
        i = edges[a]
        for b in range(a + 1, len(edges)):
            j = edges[b]
            if j == i + 1:
                continue
            pair = min(pair, nearest(p, i, j)[5])
        delta = p[i + 1] - p[i]
        count = max(1, int(np.ceil(np.sqrt(delta @ delta) / 0.00005)))
        # Include the radius of the thread on centreline and two rings.
        for s in range(count + 1):
            x, y, z = p[i] + delta * (s / count)
            samples += 1
            for k in range(17):
                r = 0.0 if k == 0 else (0.7 if k < 9 else 1.0) * RADIUS
                angle = k * np.pi / 4
                xx = x + r * np.cos(angle)
                yy = y + r * np.sin(angle)
                l, h, d = local(lip, u, y0, yy)
                hgt = ground(grid, material_x(xx, l, h, d), yy)
                skin = min(skin, z - hgt - np.sqrt(max(0.0, RADIUS**2 - r**2)))
    return pair - 2 * RADIUS, skin, samples


def crossing_sides(a, b):
    # Project along a fixed oblique direction relative to the standing strands.
    # A visual winding diagnostic only. Open ends have no knot invariant.
    q = b[0] - a[0]
    q /= np.linalg.norm(q)
    horizontal = np.cross([0.0, 0.0, 1.0], q)
    vertical = np.array([0.0, 0.0, 1.0])
    angle = 0.1
    T = np.array(
        [
            q,
            horizontal * np.cos(angle) + vertical * np.sin(angle),
            vertical * np.cos(angle) - horizontal * np.sin(angle),
        ]
    ).T
    a, b = a @ T, b @ T
    u = np.diff(a, axis=0)[:, None, :]
    v = np.diff(b, axis=0)[None, :, :]
    w = b[None, :-1, :] - a[:-1, None, :]
    den = u[:, :, 0] * v[:, :, 2] - u[:, :, 2] * v[:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[:, :, 0] * v[:, :, 2] - w[:, :, 2] * v[:, :, 0]) / den
        t = (w[:, :, 0] * u[:, :, 2] - w[:, :, 2] * u[:, :, 0]) / den
    sides = []
    for i, j in zip(*np.where((t >= 0) & (t < 1) & (s >= 0) & (s < 1))):
        y = a[i, 1] + u[i, 0, 1] * s[i, j] - b[j, 1] - v[0, j, 1] * t[i, j]
        sides.append(int(np.sign(y)))
    return sides


def audit(folder):
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    if (
        not setup["simulated"]
        or setup["scene_sha256"] != input_sha(SCENE)
        or setup["state_sha256"] != sha(folder / "state.npz")
    ):
        raise ValueError("State or source mismatch")
    with np.load(folder / "state.npz") as data:
        a = {k: data[k] for k in data}
    ticks = a["ticks"]
    if not (
        np.array_equal(ticks, np.arange(len(ticks)) * setup["stride"])
        and ticks[-1] == setup["last_complete_step"]
        and all(
            np.isfinite(x).all()
            for k, x in a.items()
            if k not in ("meta", "pad_checks")
        )
        and np.isfinite(a["meta"][1:]).all()
    ):
        raise ValueError("Incomplete or nonfinite record")
    grid = surface()[0]
    soft = None
    if setup.get("pad") == "flex":
        from simulation.flexpad import FlexPad, quality
        from simulation.flex_tie import FlexTie

        soft = FlexPad(setup["flex"])
        sim = FlexTie(a["h"])
        if soft.cfg != sim.soft.cfg:
            raise ValueError("Changed pad parameters")
        if len(a["nodes"]) != len(ticks) or not np.isfinite(a["pad_checks"][1:]).all():
            raise ValueError("Incomplete flex record")
        grid = soft.grid
        if a["pad_checks"][1:, :2].min() <= 0 or a["pad_checks"][1:, 2].min() < 0:
            raise ValueError("Negative pad contact gap or nonpositive volume")
    clearance = []
    events = []
    for i, tick in enumerate(ticks):
        if soft is not None:
            vol = a["nodes"][i]
            xyz = vol.reshape(-1, 3)
            if quality(xyz, soft.cells, soft.det) <= 0:
                raise ValueError("Inverted pad element")
            if np.any(vol[1, :, 0, :, 0] <= vol[0, :, 0, :, 0]):
                raise ValueError("Crossed incision banks")
            soft.delta[:] = (vol - soft.ref).reshape(-1, 3)[soft.top]
            soft.raster()
            sim.soft.delta[:] = soft.delta
            if not np.allclose(sim.gap(), a["gap"][i], atol=1e-10, rtol=0):
                raise ValueError("Mismatch in tissue closure")
            if not np.allclose(
                a["h"] + soft.displacement(sim.mapping),
                a["port"][i],
                rtol=0,
                atol=1e-10,
            ):
                raise ValueError("Disconnected material point")
        p, n = a["p"][i], a["n"][i]
        clearance.append(clearances(p, n, grid, a["lip"], a["u"][i], a["h"][5, 1]))
        if tick in (0, 24000, 62000, 102000, 110000, ticks[-1]):
            events.append(
                dict(
                    time_s=round(tick * DT, 5),
                    gap_mm=(1000 * a["gap"][i]).tolist(),
                    channel_mN=a["stat"][i, 1] * 1000,
                    free=a["free"][i].astype(bool).tolist(),
                    contact_pairs=int(a["stat"][i, 2]),
                    crossing_sides=crossing_sides(p[: n[0] + 1], p[N : N + n[1] + 1]),
                )
            )
    meta = a["meta"][1:]
    c = np.asarray(clearance)
    released = ticks * DT > PULL + DROP
    result = dict(
        completed=bool(setup["complete"] and len(ticks) == setup["planned_frames"] + 1),
        fault=setup.get("fault"),
        steps=int(ticks[-1]),
        saved_states=len(ticks),
        exposed_samples=int(c[:, 2].sum()),
        min_saved_surface_gap_mm=float(c[:, 1].min() * 1000),
        min_saved_self_gap_mm=float(c[:, 0].min() * 1000),
        min_substep_candidate_gap_mm=float((meta[:, 0].min() - 2 * RADIUS) * 1000),
        peak_local_abs_strain=float(meta[:, 1].max()),
        max_material_balance_error_m=float(np.abs(a["balance"]).max()),
        pad_projection_count=int(meta[:, 2].sum()),
        release_verified=bool(
            np.any(released)
            and np.all(a["free"] == released[:, None])
            and np.ptp(a["stat"][released, 3:5], axis=0).max() == 0
        ),
        events=events,
    )
    if soft is not None:
        result.update(
            min_substep_skin_gap_mm=float(1e3 * a["pad_checks"][1:, 2].min()),
            min_volume_ratio=float(a["pad_checks"][:, 0].min()),
            min_bank_separation_mm=float(1e3 * a["pad_checks"][:, 1].min()),
            peak_xyz_motion_mm=(
                1000 * np.abs(a["nodes"] - soft.ref).max(axis=(0, 1, 2, 3, 4))
            ).tolist(),
            min_width_mm=(1000 * a["gap"].min(axis=0)).tolist(),
            bridge_segments=setup["bridge_segments"],
        )
    if "physics_ms" in a:
        result["physics_ms_median_p95"] = np.percentile(
            a["physics_ms"][1:], [50, 95]
        ).tolist()
    result["passed"] = bool(
        result["completed"]
        and result["release_verified"]
        and not result["fault"]
        and result["min_saved_surface_gap_mm"] >= 0
        and result["min_saved_self_gap_mm"] >= 0
        and result["min_substep_candidate_gap_mm"] >= 0
        and result["max_material_balance_error_m"] < 1e-9
    )
    (folder / "audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    success = True
    for folder in parser.parse_args().folders:
        result = audit(folder)
        print(folder, {k: v for k, v in result.items() if k != "events"}, flush=True)
        success &= result["passed"]
    raise SystemExit(int(not success))
