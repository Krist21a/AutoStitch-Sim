"""Post-run checks using raw forces, quaternions and filament vertices only."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from simulation.needle import geometry
from simulation.sources import ROOT, sha


def crossing(points, plane, descending):
    y = points[:, 1]
    ids = (
        np.flatnonzero((y[:-1] >= plane) & (y[1:] < plane))
        if descending
        else np.flatnonzero((y[:-1] <= plane) & (y[1:] > plane))
    )
    for i in ids:
        ratio = (plane - y[i]) / (y[i + 1] - y[i])
        yield i, points[i] + ratio * (points[i + 1] - points[i])


def audit(directory):
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    setup = json.loads((directory / "setup.json").read_text(encoding="utf-8"))
    rows = list(map(json.loads, (directory / "steps.jsonl").open(encoding="utf-8")))
    checks = []

    def check(value, name):
        if not value:
            checks.append(name)

    check(
        len(rows) == result["ticks"]
        and all(i == x["step"] for i, x in enumerate(rows)),
        "incomplete trace",
    )
    check(result["complete"] and rows[-1]["phase"] == "Done", "motion did not finish")
    check(not any(x["msg"] or x["fault"] for x in rows), "controller stop")
    check(
        np.max([x["rcm_mm"] for x in rows]) <= 0.1
        and min(x["gap_mm"] for x in rows) >= 1,
        "geometry",
    )
    forces = np.array([x["load_n"] for x in rows]).reshape(-1, 2, 2)
    states = (forces.min(axis=2) > 0.005) @ np.array([1, 2])
    # Require ordered sustained single/double/single grip in air.
    held = np.where([bool(x["support"]) for x in rows], 0, states)
    runs = [(int(s), len(list(g))) for s, g in groupby(held)]
    order = iter([s for s, count in runs if count >= 10])
    check(all(k in order for k in (1, 3, 2)), "missing ordered transfer")
    occupied = np.flatnonzero(held)
    interrupted = (
        int(np.count_nonzero(held[occupied[0] : occupied[-1]] == 0))
        if len(occupied)
        else 0
    )
    check(interrupted == 0, "interrupted opposing pad confirmation")
    extra = {"interrupted_ticks": interrupted}
    if result["stage"] in ("s3", "s4"):
        check(
            states[-1] == 0
            and any(x.startswith("saddle") for x in rows[-1]["support"]),
            "release",
        )
    else:
        check(states[-1] == 2, "final receiver")
        cfg = yaml.safe_load(
            (ROOT / "configs/training.yaml").read_text(encoding="utf-8")
        )
        check(
            setup["source"]["configs/training.yaml"]
            == sha(ROOT / "configs/training.yaml"),
            "material config changed",
        )
        extra["peak_line_mN"] = max(x["material"]["tension_mN"] for x in rows)
        if (directory / "end.npz").exists():
            strand = np.load(directory / "end.npz")["thread"]
            wire = np.array([x["wire"] for x in rows])
            rot = Rotation.from_quat(np.roll(wire[:, 3:], -1, axis=1))
            tail = rot.apply(geometry()[2][-1]) + wire[:, :3]
            tip = rot.apply(geometry()[2][0]) + wire[:, :3]
            check(np.linalg.norm(tail[-1] - strand[0]) < 1e-8, "tail lost line")
            extra["max_final_extension_pct"] = float(
                100
                * (
                    np.max(np.linalg.norm(np.diff(strand, axis=0), axis=1))
                    / cfg["thread_step"]
                    - 1
                )
            )
            events = []
            for i, y in enumerate(cfg["planes_y"]):
                fronts = list(crossing(tip, y, True))
                backs = list(crossing(tail, y, True))
                h = rows[-1]["material"]["holes"][i]
                if h is None or len(fronts) != 1 or len(backs) != 1:
                    checks.append(f"sheet {i} missing or repeated crossing")
                    continue
                thread = list(crossing(strand, y, False))
                check(
                    any(
                        np.linalg.norm(p - h) < cfg["thread_radius"] for _, p in thread
                    ),
                    f"sheet {i} no retained line",
                )
                tail_offset = np.linalg.norm(backs[0][1] - h)
                check(tail_offset < cfg["tail_tolerance_m"], f"sheet {i} tail miss")
                puncture = next(
                    j
                    for j, x in enumerate(rows)
                    if x["material"]["holes"][i] is not None
                )
                events.append(
                    dict(
                        tip_step=int(fronts[0][0]),
                        puncture_step=puncture,
                        tail_step=int(backs[0][0]),
                        tail_offset_mm=tail_offset * 1000,
                    )
                )
            if len(events) == 2:
                a, b = events
                check(
                    a["tip_step"]
                    < a["puncture_step"]
                    < b["tip_step"]
                    < b["puncture_step"]
                    < a["tail_step"]
                    < b["tail_step"],
                    "event order",
                )
            extra["events"] = events
        else:
            checks.append("no final filament")
    return dict(
        run=directory.name,
        passed=not checks,
        failures=checks,
        contact_runs=runs,
        **extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directories", nargs="+", type=Path)
    failed = False
    for path in p.parse_args().directories:
        item = audit(path)
        print(json.dumps(item), flush=True)
        failed |= not item["passed"]
    raise SystemExit(int(failed))
