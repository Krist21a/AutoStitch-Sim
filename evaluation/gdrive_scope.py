"""Standalone, read-only dVRK scene inspection. No simulator or controller inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack

import numpy as np
from scipy.spatial.transform import Rotation
from simulation.scene_geometry import _chunks, _pose, _decompress, COMPARISONS

FILES = {
    "dVRK-suturing.ttt": COMPARISONS["3.DVRKSurRob/dVRK-suturing.ttt"],
    "dVRK-suturing_needle_insertion_point.ttt": "c9cce15d1bb44aa760cd6042605dbfa66aeebdba8606782d768e76f46a8d73dd",
}


def inspect(path):
    if "quarantine" in path.resolve().parts:
        raise ValueError(path)
    data = path.read_bytes()
    if sha256(data).hexdigest() != FILES[path.name]:
        raise ValueError(f"Unknown scene version {path.name}")
    objects = {}
    lookup = {}
    for kind, raw in _chunks(_decompress(data)):
        if kind not in (b"JNT", b"SHP", b"DMY", b"RSN"):
            continue
        props = dict(_chunks(raw))
        name = props[b"Ali"][4:].decode()
        idx, parent = unpack("<ii", props[b"Ids"])
        pose = np.frombuffer(props[b"_fq"], "<f8")
        t = _pose(pose[:4], pose[4:])
        if kind == b"JNT":
            delta = np.eye(4)
            (value,) = unpack("<d", props[b"_rt"])
            (joint_type,) = unpack("<i", props[b"Jtt"])
            if joint_type == 10:
                delta[:3, :3] = Rotation.from_rotvec([0.0, 0.0, value]).as_matrix()
            elif joint_type == 11:
                delta[2, 3] = value
            else:
                raise ValueError(name)
            t = t @ delta
        objects[idx] = (name, parent, t, props)
        lookup[name] = idx

    def chain(name):
        idx = lookup[name]
        w = np.eye(4)
        names = []
        while idx != -1:
            name, idx, t, _ = objects[idx]
            names.append(name)
            w = t @ w
        return names, w

    centers = {}
    for arm, side in ((1, "L"), (2, "R")):
        tips = []
        for jaw in "LR":
            names, pose = chain(f"PSM{arm}_JawTip_{jaw}")
            if side + "_Prismatic_joint" not in names or f"J1_TOOL{arm}" not in names:
                raise ValueError("Unexpected attachment")
            tips.append(pose[:, 3])
        centers[f"PSM{arm}"] = np.mean(tips, axis=0)
    if "J1_TOOL1" not in chain("Needle")[0]:
        raise ValueError("Saved scene does not start on PSM1")
    eyes = {}
    for eye in ("left", "right"):
        name = "Vision_sensor_" + eye
        props = objects[lookup[name]][3]
        x, y = unpack("<ii", props[b"Res"])
        fov = unpack("<4d", props[b"_cp"])[1]
        f = max(x, y) / (2 * np.tan(fov / 2))
        # Same optical axes and one-based pixel convention as captureEye.
        cam = chain(name)[1] @ np.diag([-1, -1, 1, 1])
        pixels = {}
        for tool, center in centers.items():
            a, b, z, _ = np.linalg.solve(cam, center)
            uv = [(x + 1) / 2 + f * a / z, (y + 1) / 2 + f * b / z]
            if not (z > 0 and 1 <= uv[0] <= x and 1 <= uv[1] <= y):
                raise ValueError(tool + " outside sensor")
            pixels[tool] = np.round(uv, 3).tolist()
        if not pixels["PSM2"][0] < (x + 1) / 2 < pixels["PSM1"][0]:
            raise ValueError("Unexpected projection")
        eyes[eye] = dict(resolution=[x, y], jaw_centers_px_1_based=pixels)
    return dict(saved_needle_parent_chain="TOOL1 / PSM1 / L", eyes=eyes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps({name: inspect(args.folder / name) for name in FILES}, indent=2))
