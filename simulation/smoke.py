"""Independent interactive and EGL checks."""

import argparse
import json
import os
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

XML = """<mujoco><worldbody>
<light pos="1 1 3" dir="-.3 -.3 -1"/><light pos="-1 0 2"/>
<geom type="plane" size="2 2 .1" rgba=".55 .55 .55 1"/>
<camera name="top" pos="0 0 1" fovy="45"/>
<geom type="box" size=".1 .1 .1" pos="0 0 .1" rgba=".8 .15 .1 1"/>
</worldbody></mujoco>"""


def render(out):
    assert os.environ.get("MUJOCO_GL") == "egl"
    from OpenGL import GL

    out.mkdir(exist_ok=False, parents=True)
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    with mj.Renderer(m, 480, 640) as r:
        frames = []
        for i, z in enumerate([1.0, 1.0, 1.0, 1.2]):
            m.cam_pos[0, 2] = z
            mj.mj_forward(m, d)
            r.update_scene(d, camera="top")
            r.disable_depth_rendering()
            rgb = r.render().copy()
            r.enable_depth_rendering()
            depth = r.render().copy()
            Image.fromarray(rgb).save(out / f"{i}.png")
            np.save(out / f"{i}.npy", depth)
            h = float(depth[240, 320])
            frames.append(
                dict(z=z, depth=h, error=h - (z - 0.2), floor=float(depth[60, 60]))
            )
            assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
            assert depth.shape == (480, 640) and depth.dtype == np.float32
            assert (
                np.isfinite(depth).all()
                and depth.min() > 0
                and abs(h - z + 0.2) <= 0.001
            )
            assert abs(depth[60, 60] - z) <= 0.001 and np.ptp(rgb) > 80
        assert frames[-1]["depth"] > frames[0]["depth"]
        info = dict(
            frames=frames,
            xml=XML,
            renderer=GL.glGetString(GL.GL_RENDERER).decode(),
            driver=GL.glGetString(GL.GL_VERSION).decode(),
        )
        (out / "result.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8", newline="\n"
        )
        print(info)


def interactive(seconds):
    import threading

    import mujoco.viewer

    existing = set(threading.enumerate())
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    paused = False

    def key(k):
        nonlocal paused
        if k == 32:
            paused = not paused
            print("paused", paused, d.time, flush=True)

    with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
        v.cam.type = mj.mjtCamera.mjCAMERA_FREE
        t = time.monotonic()
        n = 0
        while v.is_running() and (not seconds or time.monotonic() - t < seconds):
            if not paused:
                mj.mj_step(m, d)
            v.sync()
            if n % 50 == 0:
                print("camera", v.cam.azimuth, v.cam.elevation, flush=True)
            n += 1
            time.sleep(0.005)
        print("sync", n, "sim time", d.time)
    for thread in set(threading.enumerate()) - existing:
        if "_launch_internal" in thread.name:
            thread.join(5)
            assert not thread.is_alive()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--viewer", action="store_true")
    g.add_argument("--offscreen", action="store_true")
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--out", type=Path, default=Path("runs") / str(time.time_ns()))
    a = p.parse_args()
    if a.viewer:
        interactive(a.seconds)
    else:
        render(a.out)
