"""Recompute radial floor and all-pairs clearance from the recorded tube."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from simulation.closure import ground
from simulation.filament import nearest
from simulation.running_thread import RADIUS, seat
from simulation.wound import endpoints


@njit(cache=True)
def gaps(p, edges, g):
    skin = 1.0
    pair = 1.0
    samples = 0
    for k in range(len(edges)):
        i = edges[k]
        for a in range(k + 1, len(edges)):
            j = edges[a]
            if j > i + 1:
                pair = min(pair, nearest(p, i, j)[5] - 2 * RADIUS)
        d = p[i + 1] - p[i]
        n = max(1, int(np.ceil(np.sqrt(d @ d) / 0.00005)))
        for a in range(n + 1):
            x, y, z = p[i] + a / n * d
            samples += 1
            for h in range(17):
                r = (0.0 if h == 0 else 0.7 if h < 9 else 1.0) * RADIUS
                angle = h * np.pi / 4
                level = ground(g, x + r * np.cos(angle), y + r * np.sin(angle))
                skin = min(skin, z - level - np.sqrt(max(0.0, RADIUS**2 - r * r)))
    return skin, pair, samples


def exterior(p, holes, g):
    # Reconstruct guide positions from the observed crossings. Include both
    # ends of every exterior span, omit the sleeves and sub-surface channels.
    def index(a):
        v = a.copy()
        v[2] = max(v[2], seat(g, *v[:2]))
        err = np.linalg.norm(p - v, axis=1)
        if err.min() > 1e-9:
            raise ValueError("Missing portal guide")
        return int(err.argmin())

    spans = []
    for i in range(0, len(holes) + 1, 4):
        lo = index(holes[i - 1] if i else p[0])
        hi = index(holes[i] if i < len(holes) else p[-1])
        if hi <= lo:
            raise ValueError("Inverted exterior span")
        spans.append(np.arange(lo, hi))
    return spans


def audit(folder):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    from evaluation.flex_audit import RecordedSurface

    skin = RecordedSurface(folder)
    holes = np.asarray(result["tails"])
    data = []
    stats = []
    reserve = []
    tension = []
    with (folder / "steps.jsonl").open(encoding="utf-8") as f:
        for i, row in enumerate(map(json.loads, f)):
            m = row["thread"]
            if row["step"] != i or not m:
                raise ValueError("Missing dynamic state")
            stats.append([*m["projections"], *m["gap_mm"], m["strain"]])
            tension.append(row["material"]["tension_mN"])
            if "reserve_mm" in m:
                reserve.append(m["reserve_mm"])
            if i % 16 == 0 or row["phase"] == "Done" or row["fault"]:
                g = skin.grid(i)
                p = np.array(row["filament_m"])
                tail = endpoints(np.array(row["wire"]))[1]
                if not np.isfinite(p).all() or np.linalg.norm(p[-1] - tail) > 1e-9:
                    raise ValueError("Detached filament")
                pieces = exterior(p, holes[: row["material"]["tail"]], g)
                if "spans" in m and [len(x) + 1 for x in pieces] != m["spans"]:
                    raise ValueError("Incorrect span lengths")
                data.append([i, *gaps(p, np.concatenate(pieces), g)])
    a = np.array(data)
    b = np.array(stats)
    if not np.isfinite(b).all():
        raise ValueError("Nonfinite contact log")
    report = dict(
        passed=bool(
            result["phase"] == "Done"
            and not result["fault"]
            and a[:, 1:3].min() >= 0
            and b[:, 4:8].min() >= 0
        ),
        ticks=len(stats),
        sampled_frames=len(data),
        sampled_points=int(a[:, 3].sum()),
        sample_min_surface_mm=float(a[:, 1].min() * 1000),
        sample_min_self_mm=float(a[:, 2].min() * 1000),
        sample_worst_ticks=a[a[:, 1:3].argmin(0), 0].astype(int).tolist(),
        order=["surface", "self", "instrument", "needle"],
        ticks_with_contact=(b[:, :4] > 0).sum(0).tolist(),
        ticks_with_overlap=(b[:, 4:8] < 0).sum(0).tolist(),
        substep_min_mm_capped_at_0_05=b[:, 4:8].min(0).tolist(),
        peak_strain=float(b[:, 8].max()),
        p95_strain=float(np.percentile(b[:, 8], 95)),
        peak_pull_mN=max(tension),
        reserve_range_mm=[min(reserve), max(reserve)] if reserve else None,
    )
    (folder / "thread.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    ok = True
    for path in p.parse_args().folders:
        report = audit(path)
        print(path, report, flush=True)
        ok &= report["passed"]
    raise SystemExit(int(not ok))
