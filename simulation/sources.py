"""Only pre-indexed, approved assets may enter the simulator."""

import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = Path(
    os.getenv("AUTOSTITCH_BUNDLE", ROOT.parent.parent / "AutoStitch-Sim")
).resolve()
RAW = Path(
    os.getenv("AUTOSTITCH_RAW", ROOT.parent.parent / "reference-expanded")
).resolve()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


START = "reference/autostitch/VisionRegrasp/input/starts.csv"
CAM = "reference/autostitch/VisionCycle/report/two7/calibration.csv"
SCENE = "reference/autostitch/VisionRegrasp/input/ScopeOblique.ttt"
BASELINE = "calibration/scene_reference.json"
PORTABLE = os.getenv("AUTOSTITCH_PORTABLE", "auto")
if PORTABLE not in ("auto", "1", "0"):
    raise ValueError("AUTOSTITCH_PORTABLE must be 1, 0 or auto")
PORTABLE = PORTABLE == "1" or (
    PORTABLE == "auto"
    and not (
        (B / "reports/asset_inventory.csv").is_file() and (RAW / BASELINE).is_file()
    )
)
if PORTABLE:
    records, denied, approved = [], set(), {}
else:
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
    for line in (B / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, name = line.split(maxsplit=1)
        if name in (
            "calibration/scene_reference.json",
            "assets/ur_description/ur5.urdf",
            "assets/ur_description/ur5e.urdf",
        ):
            approved[name] = h

    for name in (START, CAM, SCENE):
        approved[name] = next(r["sha256"] for r in records if r["logical_path"] == name)


def asset(name):
    p = (RAW / name).resolve()
    if name not in approved or not p.is_relative_to(RAW) or "quarantine" in p.parts:
        raise ValueError(name)
    h = sha(p)
    if h in denied or h != approved[name]:
        raise ValueError(name)
    return p


def baseline():
    if PORTABLE:
        from .portable import mechanism

        return mechanism()
    return json.loads(asset(BASELINE).read_text(encoding="utf-8"))


def camera_rows():
    if PORTABLE:
        from .portable import DIR, eyes, verify

        verify()
        return eyes(DIR / "installed.xml")
    import numpy as np

    return np.loadtxt(asset(CAM), delimiter=",", encoding="utf-8")


def input_sha(name):
    """Use the digest of the inputs actually in use. Keep raw and portable runs distinct."""
    if not PORTABLE:
        return sha(asset(name))
    from .portable import DIR, verify

    verify()
    return sha(
        DIR
        / {SCENE: "manifest.json", CAM: "installed.xml", BASELINE: "mechanism.json"}[
            name
        ]
    )
