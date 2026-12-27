"""Verified scene inputs for a clone without the source migration bundle."""

import json
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .sources import ROOT, sha

DIR = ROOT / "scene"
MODELS = {"ur5e_negative_x": "installed.xml", "scene_only": "reference.xml"}


@lru_cache(None)
def verify(folder=DIR):
    """Fail on partial downloads, renamed dependencies or escaped mesh paths."""
    manifest = folder / "manifest.json"
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if info["format"] != 1:
        raise ValueError("Unsupported AutoStitch scene version")
    names = {"workpiece.npz", "mechanism.json", *MODELS.values()}
    for name in MODELS.values():
        doc = ET.parse(folder / name)
        for node in doc.findall(".//*[@file]"):
            mesh = Path(node.attrib["file"])
            if (
                node.tag != "mesh"
                or mesh.name != node.attrib["file"]
                or mesh.suffix not in {".obj", ".stl"}
            ):
                raise ValueError(f"Non-local mesh in {name}")
            names.add(mesh.name)
    if set(info["files"]) != names:
        raise ValueError("Scene file list mismatch")
    for name, digest in info["files"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or damaged scene file: {name}")
    return info


def model_path(config):
    mounting = config["provisional"]["mounting"]
    if verify()["configs"][mounting] != config:
        raise ValueError("Configuration differs from the exported MuJoCo model")
    return DIR / MODELS[mounting]


def mechanism():
    verify()
    # layout() adjusts the fixed stations of its own copy on each call.
    return json.loads((DIR / "mechanism.json").read_text(encoding="utf-8"))


def arrays(*keys):
    verify()
    with np.load(DIR / "workpiece.npz", allow_pickle=False) as data:
        return tuple(data[k] for k in keys)


def eyes(xml):
    """Invert build.add_workspace's camera conventions for two fixed world cameras."""
    from .scene_geometry import EYES

    doc = ET.parse(xml)
    result = []
    for name in EYES:
        a = doc.find(f"./worldbody/camera[@name='{name}']").attrib
        w, h = np.fromstring(a["resolution"], sep=" ")
        fov = 2 * np.arctan(np.tan(np.deg2rad(float(a["fovy"])) / 2) * max(w, h) / h)
        quat = np.fromstring(a["quat"], sep=" ")
        R = Rotation.from_quat(np.roll(quat, -1)).as_matrix() @ np.diag([-1, 1, -1])
        pose = np.column_stack((R, np.fromstring(a["pos"], sep=" ")))
        result.append(np.r_[w, h, fov, pose.ravel()])
    return np.stack(result)
