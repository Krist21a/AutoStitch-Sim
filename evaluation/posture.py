"""Compare the installed empty-instrument reset with the former preload pose."""

import argparse
import json
from pathlib import Path

import mujoco as mj
from PIL import Image

from evaluation.run import actual
from simulation.backend import Backend
from simulation.mounts import CONFIGS, INSTALLED
from simulation.upright import UprightBench
from simulation.views import VIEWS, camera, options
from simulation.visibility import JawVisibility


def measure(b):
    """World +Y goes from the workpiece toward the bases. Lengths in mm."""
    gap, pair = b.distance()
    result = dict(
        gap_mm=1000 * gap, nearest=pair, visible=JawVisibility(b).counts(b).tolist()
    )
    for k, side in enumerate("LR"):
        shoulder_axis = b.d.body(side + "2").xmat.reshape(3, 3)[:, 2]
        elbow = b.d.body(side + "3").xpos
        base = b.d.body(side + "base").xpos
        # The rail opens along the tool flange's local +Z.
        normal = b.d.body(side + "6").xmat.reshape(3, 3)[:, 2]
        tcp, rcm = actual(b, k)
        result[side] = dict(
            base_mm=(1000 * base).tolist(),
            port_mm=(1000 * b.d.site(side + "port").xpos).tolist(),
            shoulder_axis=shoulder_axis.tolist(),
            elbow_from_base_mm=(1000 * (elbow - base)).tolist(),
            rail_toward_pad=float(-normal[1]),
            tcp_mm=(1000 * tcp[:3, 3]).tolist(),
            rcm_mm=1000 * rcm,
        )
    return result


def compare(dst):
    dst.mkdir(parents=True, exist_ok=False)
    upright = UprightBench()
    front = camera(upright, VIEWS["bench"])
    report = {}
    # Compare the actual reset paths, using one viewpoint and the same meshes.
    for label, b in (("before", Backend(CONFIGS[INSTALLED])), ("after", upright)):
        report[label] = measure(b)
        with mj.Renderer(b.m, 900, 1600) as render:
            render.update_scene(b.d, camera=front, scene_option=options())
            Image.fromarray(render.render()).save(dst / f"{label}.png")
    (dst / "posture.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    compare(parser.parse_args().output)
