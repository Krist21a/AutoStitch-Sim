"""Produce comparable rows, including stops before release and load ramp."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from evaluation.carriage import verify
from evaluation.experiment import save
from simulation.mounts import CONFIGS
from simulation.running_thread import PITCH
from simulation.sources import ROOT


def report(folder):
    setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    config = setup["params"]
    load = setup["load_mN"]
    point = not config.get("distributed", False)
    wrap = config.get("wrap", True)
    phases = result["phases"]
    last = result["last"]
    completed = result["phase"] == "Done" and not result["fault"]
    pull = phases.get("Oppose" if wrap else "Tension")
    after = phases.get("Relax")
    support = result.get("loaded")
    reason = result["fault"]
    if pull:
        baseline = np.asarray(pull["spans_mm"])[[0, 3]]
    peak_load = 0.0
    passed_load = False
    peak_back = 0.0
    peak_turn = 0.0
    arc = 0.0
    closest = np.inf
    peak_oppose = np.zeros(2)
    slip = None
    reason_phase = None
    peaks = {}
    hold = None
    count = 0
    slide_positions, slide_velocities = [], []
    max_drift = 0.0
    observed_min = np.full(5, np.inf)
    line_at_end = None
    release = None
    m_after = None
    measurements = 0
    # The two exterior spans share no interior portals. Their loss of
    # rest length measures net material returning through each outer hole.
    log = folder / "steps.jsonl"
    if not log.exists() and not completed and result["phase"] == "Acquire":
        from io import StringIO

        stream = StringIO("")
    else:
        stream = log.open(encoding="utf-8")
    with stream:
        for row in map(json.loads, stream):
            phase = row["command_phase"]
            if not row["fault"] and (
                row["step"] != count or abs(row["sim_s"] - (count + 1) * 0.01) > 1e-7
            ):
                raise ValueError(f"Missing control sample in {folder} at {count}")
            count += 1
            max_drift = max(max_drift, row["drift_um"])
            observed_min = np.minimum(observed_min, row["contact_gap_mm"])
            if row["fault"]:
                reason_phase = phase
                break
            slide_positions.append([q[6] for q in row["q"]])
            slide_velocities.append(np.array(row["dq"]).reshape(2, 11)[:, 6])
            peaks[phase] = max(peaks.get(phase, 0.0), row["eps"])
            if phase == "Wind" and "line_rad" in row:
                measurements += 1
                line_at_end = row["line_rad"]
                peak_turn = max(peak_turn, abs(row["line_rad"]))
                closest = min(closest, row["other_jaw_mm"])
                arc = max(arc, row["tcp_rad"])
            if phase == "Oppose":
                force = np.linalg.norm(np.asarray(row["tactile_mN"])[:, 2:], axis=1)
                peak_oppose = np.maximum(peak_oppose, force)
            if phase in ("Open", "Relax") and pull:
                delta = baseline - np.asarray(row["spans_mm"])[[0, 3]]
                peak_back = max(peak_back, float(max(delta)))
            if phase == "Relax":
                if release is None:
                    release = row
                if (
                    row["external_mN"] == 0
                    and m_after is None
                    and row["sim_s"] - release["sim_s"] >= 1.0 - 1.0e-8
                ):
                    m_after = row
                peak_load = max(peak_load, row["external_mN"])
                if abs(row["external_mN"] - load) < 1.0e-8:
                    passed_load = True
                    hold = row
    if passed_load and completed:
        slip = bool(peak_back >= PITCH * 1000)
    elif peak_back >= PITCH * 1000:
        slip = True
    if not completed and not reason:
        raise ValueError("Missing stop reason")
    if completed and (
        not passed_load
        or not after
        or not pull
        or result["peak_rcm_mm"] >= 0.1
        or min(result["minimum_mm"]) < 0
        or result["min_robot_mm"] < 1.0
        or not setup.get("same_state")
        or not np.isfinite(observed_min).all()
        or min(observed_min) < 0
        or not np.allclose(observed_min, result["minimum_mm"], atol=1.0e-12, rtol=0)
        or max_drift > 1.0e-4
        or result.get("min_volume_ratio", 1.0) <= 0
        or result.get("minimum_wall_mm", 0.0) < 0.0
        or count * round(0.01 / config["dt_s"]) != result["step_count"]
        or not last["docked"]
    ):
        raise ValueError("Inconsistent completion")
    motion = yaml.safe_load(
        (ROOT / CONFIGS[setup["mounting"]]).read_text(encoding="utf-8")
    )["provisional"]
    carriage = verify(
        np.asarray(setup["home"])[:, 6],
        np.asarray(slide_positions),
        np.asarray(slide_velocities),
        motion["acceleration"][6],
        motion["control_dt"],
        motion["physics_dt"],
        0.005 if setup["driver"] == "R" else 0.0,
    )
    return {
        "name": folder.parent.name if folder.name == "finish" else folder.name,
        "mode": setup["mode"],
        "source": setup["handoff_sha"],
        "identical_handoff": setup.get("same_state"),
        "max_drift_um": max_drift,
        "step_count": result["step_count"],
        "volume_ratio": result.get("min_volume_ratio"),
        "wall_gap_mm": result.get("minimum_wall_mm"),
        "winding_samples": measurements,
        "strand_at_wind_end_deg": float(np.degrees(line_at_end))
        if measurements
        else None,
        "one_second_mm": m_after["widths_mm"] if m_after else None,
        "release_mm": release["widths_mm"] if release else None,
        "substep_ms": config["dt_s"] * 1000,
        "sensor_views": result.get("visible_eyes"),
        "winding": wrap,
        "force_boundary": "eyelets" if point else "distributed",
        "requested_mN": load,
        "attained_mN": peak_load,
        "completed": completed and carriage["passed"],
        "sequence_finished": completed,
        "carriage": carriage,
        "cycles": count,
        "stop_reason": reason,
        "stop_phase": reason_phase,
        "params": config,
        "strain_by_phase": peaks,
        "peak_strain": result["peak_strain"],
        "rcm_mm": result["peak_rcm_mm"],
        "minimum_robot_mm": result["min_robot_mm"],
        "minimum_contact_mm": result["minimum_mm"],
        "peak_bilateral_mN": result["peak_bilateral_mN"],
        "angular_sweep_deg": float(np.degrees(arc)) if measurements else None,
        "projected_strand_deg": float(np.degrees(peak_turn)) if measurements else None,
        "other_jaw_gap_mm": float(closest) if np.isfinite(closest) else None,
        "oppose_peak_mN": peak_oppose.tolist(),
        "grip_loss": "slipped" in reason,
        "maximum_return_mm": peak_back if pull else None,
        "returned_one_pitch": slip,
        "initial_mm": result["initial_mm"],
        "at_pull_mm": pull["widths_mm"] if pull else None,
        "full_load_mm": hold["widths_mm"] if hold else None,
        "plateau_mm": support["widths_mm"] if support and passed_load else None,
        "final_mm": after["widths_mm"] if after and completed else None,
        "rebound_mm": (np.asarray(after["widths_mm"]) - pull["widths_mm"]).tolist()
        if after and completed
        else None,
        "stop_mm": last.get("widths_mm") if not completed else None,
    }


def paired_prefix(a, b):
    """Require the whole pre-perturbation record to agree, including the release."""
    from itertools import zip_longest

    left, right = [
        json.loads((p / "setup.json").read_text(encoding="utf-8")) for p in (a, b)
    ]
    if (
        not left["same_state"]
        or not right["same_state"]
        or left["handoff_sha"] != right["handoff_sha"]
    ):
        raise ValueError("Different S7 material snapshots")
    matched = 0
    released = False
    with (
        (a / "steps.jsonl").open(encoding="utf-8") as x,
        (b / "steps.jsonl").open(encoding="utf-8") as y,
    ):
        for i, (u, v) in enumerate(zip_longest(x, y)):
            if u is None or v is None:
                raise ValueError("Truncated matching interval")
            p, q = json.loads(u), json.loads(v)
            if p["external_mN"] != q["external_mN"]:
                if (
                    not released
                    or p["command_phase"] != "Relax"
                    or q["command_phase"] != "Relax"
                ):
                    raise ValueError("Unexpected external force before release")
                return {
                    "identical_cycles": matched,
                    "load_onset_cycle": i,
                    "handoff_sha": left["handoff_sha"],
                }
            if p != q or p["step"] != i or p["fault"]:
                keys = sorted(k for k in set(p) | set(q) if p.get(k) != q.get(k))
                raise ValueError(f"Pre-load mismatch or fault at {i}, fields {keys}")
            released |= p["command_phase"] == "Relax"
            matched += 1
    if not matched or not released or left["load_mN"] != right["load_mN"]:
        raise ValueError("No complete comparison")
    return {
        "identical_cycles": matched,
        "load_onset_cycle": None,
        "handoff_sha": left["handoff_sha"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also require exactly two runs identical until their loads differ",
    )
    args = p.parse_args()
    if args.compare and len(args.folders) != 2:
        p.error("--compare expects two folders")
    rows = []
    for folder in args.folders:
        row = report(folder)
        rows.append(row)
        print(
            row["name"],
            row["stop_reason"]
            or ("Done" if row["completed"] else "Carriage check failed"),
            round(row["peak_strain"], 5),
            row["attained_mN"],
            row["final_mm"],
            row["returned_one_pitch"],
        )
    if args.compare:
        comparison = paired_prefix(*args.folders)
        print(comparison)
        save(args.out, {"comparison": comparison, "cases": rows})
    else:
        save(args.out, rows)
    if not all(row["completed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
