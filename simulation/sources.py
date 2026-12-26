"""Only pre-indexed, approved assets may enter the simulator."""

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = Path(os.getenv("AUTOSTITCH_BUNDLE", ROOT.parents[1] / "AutoStitch-Sim")).resolve()
RAW = Path(
    os.getenv("AUTOSTITCH_RAW", ROOT.parents[1] / "reference-expanded")
).resolve()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


with (B / "reports/asset_inventory.csv").open(encoding="utf-8-sig") as f:
    records = list(csv.DictReader(f))
denied = {
    r["sha256"]
    for r in records
    if r["logical_path"].startswith("reference/quarantine/")
}
approved = {
    r["logical_path"]: r["sha256"]
    for r in records
    if r["logical_path"].startswith(
        ("assets/adapter/", "assets/endowrist/", "assets/ur_description/")
    )
}
for line in (B / "SHA256SUMS").read_text().splitlines():
    h, name = line.split(maxsplit=1)
    if name in (
        "calibration/scene_reference.json",
        "assets/ur_description/ur5.urdf",
        "assets/ur_description/ur5e.urdf",
    ):
        approved[name] = h


def asset(name):
    p = (RAW / name).resolve()
    if name not in approved or not p.is_relative_to(RAW) or "quarantine" in p.parts:
        raise ValueError(name)
    h = sha(p)
    if h in denied or h != approved[name]:
        raise ValueError(name)
    return p


def baseline():
    return json.loads(asset("calibration/scene_reference.json").read_text())


START = "reference/autostitch/VisionRegrasp/input/starts.csv"
CAM = "reference/autostitch/VisionCycle/report/two7/calibration.csv"
SCENE = "reference/autostitch/VisionRegrasp/input/ScopeOblique.ttt"
for name in (START, CAM, SCENE):
    approved[name] = next(r["sha256"] for r in records if r["logical_path"] == name)
