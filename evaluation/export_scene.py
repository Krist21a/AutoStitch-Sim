"""Export only the compiled scene inputs from a verified development checkout."""

import argparse
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from simulation.backend import Backend, init
from simulation.build import OUT
from simulation.closure import holes_from_run
from simulation.mounts import CONFIGS, REFERENCE
from simulation.needle import geometry
from simulation.portable import MODELS, eyes, verify
from simulation.sources import PORTABLE, baseline, camera_rows, denied, records, sha
from simulation.wound import surface


def export(folder, run):
    if PORTABLE:
        raise RuntimeError("Rebuilding requires the approved source bundle")
    folder.mkdir(parents=True, exist_ok=False)
    reference = baseline()
    fields = (
        "model",
        "scene_object",
        "new_operator_by_model",
        "scene_port_m",
        "scene_fixed_links",
        "scene_jaw_joint_limits_min_max_speed",
    )
    rig = dict(
        real_calibration=False,
        arms={s: {k: reference["arms"][s][k] for k in fields} for s in "LR"},
    )
    (folder / "mechanism.json").write_text(
        json.dumps(rig, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    vertices, faces, markers = geometry()
    grid, wound = surface()
    np.savez_compressed(
        folder / "workpiece.npz",
        vertices=vertices,
        faces=faces,
        markers=markers,
        surface=grid,
        wound=wound,
        reset_q=init(),
        right_holes=holes_from_run(run),
    )
    configs = {}
    original = denied | {r["sha256"] for r in records}
    for mode, filename in MODELS.items():
        config = CONFIGS[mode]
        Backend(config)
        configs[mode] = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
        src = OUT if mode == REFERENCE else OUT / mode
        xml = folder / filename
        shutil.copyfile(src / "bench.xml", xml)
        np.testing.assert_allclose(eyes(xml), camera_rows(), atol=1e-10, rtol=0)
        for node in ET.parse(xml).findall(".//*[@file]"):
            name = node.attrib["file"]
            p = src / name
            if (
                node.tag != "mesh"
                or p.name != name
                or p.is_symlink()
                or p.suffix not in {".stl", ".obj"}
                or sha(p) in original
            ):
                raise ValueError(f"Expected a derived local mesh: {name}")
            dst = folder / name
            if dst.exists() and sha(dst) != sha(p):
                raise ValueError(f"Mesh collision: {name}")
            shutil.copyfile(p, dst)
    files = {p.name: sha(p) for p in sorted(folder.iterdir())}
    info = dict(format=1, configs=configs, files=files)
    (folder / "manifest.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    verify(folder)
    print("Verified scene inputs", len(files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--right-run", type=Path, required=True)
    args = parser.parse_args()
    export(args.out, args.right_run)
