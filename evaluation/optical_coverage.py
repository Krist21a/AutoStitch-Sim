"""Score every saved stereo keyframe, including unavailable estimates."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from perception.stereo import Stereo, TrackingLost
from simulation.needle import geometry
from simulation.sources import camera_rows


def score(rig, path, record):
    with Image.open(path) as im:
        rgb = np.asarray(im)
    try:
        obs = rig.observe(np.hsplit(rgb, 2))
    except TrackingLost as exc:
        return dict(reason=str(exc))
    # Freeze the RGB-only result before using the wire state.
    wire = np.array(record["wire"])
    R = Rotation.from_quat(np.roll(wire[3:], -1)).as_matrix()
    truth = rig.model @ R.T + wire[:3]
    return dict(
        tip_mm=1000 * np.linalg.norm(truth[0] - obs.xyz[0]),
        angle_deg=np.rad2deg(Rotation.from_matrix(obs.pose[:3, :3] @ R.T).magnitude()),
        direct=bool(0 in obs.used),
        rms_px=obs.rms,
        used=obs.used.tolist(),
    )


def stats(records):
    accepted = [x for x in records if "tip_mm" in x]
    summary = dict(
        frames=len(records),
        estimates=len(accepted),
        refused=len(records) - len(accepted),
    )
    if accepted:
        tip = [x["tip_mm"] for x in accepted]
        summary.update(
            median_mm=np.median(tip),
            p95_mm=np.percentile(tip, 95),
            max_mm=max(tip),
            p95_angle_deg=np.percentile([x["angle_deg"] for x in accepted], 95),
        )
    return summary


def run(dirs, out):
    out.mkdir(parents=True, exist_ok=False)
    rig = Stereo(camera_rows(), geometry()[2])
    all_rows = []
    with (out / "observations.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for d in dirs:
            photos = sorted(d.glob("[0-9]*-*.png"))
            ids = {int(path.name.split("-")[0]) for path in photos}
            with (d / "steps.jsonl").open(encoding="utf-8") as raw:
                states = {i: json.loads(line) for i, line in enumerate(raw) if i in ids}
            for p in photos:
                step = int(p.name.split("-")[0])
                row = states[step]
                rec = dict(
                    run=d.name,
                    step=step,
                    frame=p.name,
                    phase=row["command_phase"],
                    **score(rig, p, row),
                )
                print(json.dumps(rec, allow_nan=False), file=f, flush=True)
                all_rows.append(rec)
    result = {d.name: stats([x for x in all_rows if x["run"] == d.name]) for d in dirs}
    result["all"] = stats(all_rows)
    result["measured_tip"] = stats([x for x in all_rows if x.get("direct") is True])
    result["inferred_tip"] = stats([x for x in all_rows if x.get("direct") is False])
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(result["all"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.directories, args.out)
