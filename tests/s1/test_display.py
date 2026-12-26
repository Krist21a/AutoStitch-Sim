"""Camera API regression and opt-in X11 presentation check."""

import os
import struct
import subprocess
import time
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
import pytest
from PIL import Image

from simulation.inspect_robot import install_camera_controls
from simulation.sources import ROOT


def test_mouse_controls_active_camera(monkeypatch):
    model = mj.MjModel.from_xml_string("<mujoco/>")
    cams = [mj.MjvCamera(), mj.MjvCamera()]
    for cam in cams:
        mj.mjv_defaultCamera(cam)
    callbacks = {}
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda w: (100, 100))
    monkeypatch.setattr(glfw, "get_window_size", lambda w: (800, 600))
    monkeypatch.setattr(glfw, "get_mouse_button", lambda w, k: k == button)
    monkeypatch.setattr(
        glfw, "set_cursor_pos_callback", lambda w, cb: callbacks.update(move=cb)
    )
    monkeypatch.setattr(
        glfw, "set_scroll_callback", lambda w, cb: callbacks.update(zoom=cb)
    )
    active = 0
    install_camera_controls(None, model, lambda: cams[active])
    button = glfw.MOUSE_BUTTON_LEFT
    callbacks["move"](None, 170, 125)
    assert cams[0].azimuth != cams[1].azimuth
    button = glfw.MOUSE_BUTTON_RIGHT
    callbacks["move"](None, 200, 150)
    assert not np.allclose(cams[0].lookat, cams[1].lookat)
    active = 1
    callbacks["zoom"](None, 0, 1)
    assert cams[1].distance < cams[0].distance
    cams[1].type = mj.mjtCamera.mjCAMERA_FIXED
    callbacks["move"](None, 260, 190)
    callbacks["zoom"](None, 0, -1)
    assert cams[1].type == mj.mjtCamera.mjCAMERA_FIXED


@pytest.mark.skipif(
    os.getenv("AUTOSTITCH_TEST_X11") != "1", reason="opens a real X11 window"
)
def test_x11_presentation(tmp_path):
    # A framebuffer read before swap can succeed even when GLX presents black.
    with (tmp_path / "launch.log").open("w") as log:
        proc = subprocess.Popen(
            [str(ROOT / "run.sh"), "s1", "--seconds", "4"], cwd=ROOT, stdout=log
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and proc.poll() is None:
                lines = (tmp_path / "launch.log").read_text().splitlines()
                if lines and (Path(lines[0]) / "window.png").is_file():
                    break
                time.sleep(0.1)
            else:
                pytest.fail("S1 did not produce a frame")
            win = subprocess.check_output(
                [
                    "xdotool",
                    "search",
                    "--onlyvisible",
                    "--all",
                    "--pid",
                    str(proc.pid),
                    "--name",
                    "AutoStitch",
                ],
                text=True,
            ).splitlines()[0]
            data = subprocess.check_output(["xwd", "-silent", "-id", win])
            header = struct.unpack_from(">25I", data)
            assert header[7] == 0 and header[11] == 32  # X11 BGRX, little endian
            offset = header[0] + 12 * header[19]
            pixels = Image.frombytes(
                "RGB", header[4:6], data[offset:], "raw", "BGRX", header[12], 1
            )
            pixels.save(tmp_path / "presented.png")
            assert np.mean(np.asarray(pixels)) > 10 and np.std(np.asarray(pixels)) > 5
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
