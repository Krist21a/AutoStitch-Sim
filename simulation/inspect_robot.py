import argparse
import json
import threading
import time

import glfw
import mujoco as mj
import numpy as np
from PIL import Image

from .backend import Backend
from .sources import ROOT
from .views import (
    VIEWS,
    camera,
    optics,
    options,
    side_by_side,
    viewport,
)
from .visibility import JawVisibility


def install_camera_controls(window, model, current_camera):
    """Use GLFW window units for cursor deltas, including on scaled displays."""
    last = glfw.get_cursor_pos(window)

    def cursor(win, x, y):
        nonlocal last
        dx, dy = x - last[0], y - last[1]
        last = x, y
        if current_camera().type == mj.mjtCamera.mjCAMERA_FIXED:
            return
        height = max(1, glfw.get_window_size(win)[1])
        for button, action in [
            (glfw.MOUSE_BUTTON_LEFT, mj.mjtMouse.mjMOUSE_ROTATE_V),
            (glfw.MOUSE_BUTTON_RIGHT, mj.mjtMouse.mjMOUSE_MOVE_V),
        ]:
            if glfw.get_mouse_button(win, button):
                mj.mjv_moveCamera(
                    model, action, dx / height, dy / height, current_camera()
                )

    def scroll(win, x, y):
        if current_camera().type == mj.mjtCamera.mjCAMERA_FIXED:
            return
        mj.mjv_moveCamera(
            model, mj.mjtMouse.mjMOUSE_ZOOM, 0, 0.05 * y, current_camera()
        )

    glfw.set_cursor_pos_callback(window, cursor)
    glfw.set_scroll_callback(window, scroll)


def sensor_images(b, cams, scene, context):
    """Render the fixed stereo sensors in the window's offscreen framebuffer."""
    pair = []
    viewport = mj.MjrRect(0, 0, 1080, 960)
    try:
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, context)
        for label in ("left", "right"):
            c = cams[VIEWS[label]]
            mj.mjv_updateScene(
                b.m, b.d, options(), None, c, mj.mjtCatBit.mjCAT_ALL, scene
            )
            optics(b.m, c, scene)
            mj.mjr_render(viewport, scene, context)
            rgb = np.empty((960, 1080, 3), np.uint8)
            mj.mjr_readPixels(rgb, None, viewport, context)
            pair.append(rgb[::-1].copy())
    finally:
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, context)
    return pair


def run(control=None, backend=Backend, *, start_state=None, argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/bench.yaml")
    s7 = getattr(control, "stage", None) == "s7"
    if backend is Backend or s7:
        p.add_argument(
            "--layout",
            choices=("original", "upright"),
            default="original",
            help="Use the upright fixture or the original installation",
        )
    if s7:
        p.add_argument("--pad", choices=("original", "flex"), default="original")
        p.add_argument("--continuous", action="store_true", help="Continue the live three stitches with both instruments")
        p.add_argument(
            "--auto", action="store_true", help="Start S7 without waiting for Enter"
        )
        p.add_argument(
            "--window-side",
            choices=("left", "right"),
            help="Fit the S7 window to one half of the primary work area",
        )
    p.add_argument(
        "--native-scope",
        action="store_true",
        help="Native sensor orientation is always enabled",
    )
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--view", choices=VIEWS, default="close" if control else "bench")
    p.add_argument("--size", type=int, default=1440)
    p.add_argument(
        "--benchmark", action="store_true", help="live 3 x 60 s instrumented input test"
    )
    args = p.parse_args(argv)
    if args.benchmark:
        args.size = 1920
        args.seconds = 186
    if not s7 and getattr(args, "layout", None) == "upright":
        from .upright import UprightBench

        backend = UprightBench
    if start_state is None:
        b = (
            backend(args.config, layout=args.layout, pad=args.pad, finishing=args.continuous)
            if s7
            else backend(args.config)
        )
        ctrl = control(b) if control else None
    else:
        b, ctrl = start_state
        if not s7 or not b.finishing or not args.continuous:
            raise ValueError("Expected the continuous S7 bench")
    if s7 and b.pad_kind == "flex":
        b.pad.soft.warm_contact()
    jaws = JawVisibility(b) if ctrl else None
    if not glfw.init():
        raise RuntimeError("GLFW initialization failed")
    title = "AutoStitch | offline simulation"
    side = getattr(args, "window_side", None)
    if s7:
        driver = "S7-left UR5" if b.driver == 0 else "S7 UR5e"
        title += f" | {driver} | {b.layout} | {b.pad_kind}"
    if start_state is not None:
        title += " | paired S8 preview"
    if side:
        x, y, width, height = glfw.get_monitor_workarea(glfw.get_primary_monitor())
        half = width // 2
        args.size = min(args.size, half - 24, (height - 96) * 16 // 9)
    w = glfw.create_window(args.size, args.size * 9 // 16, title, None, None)
    if not w:
        raise RuntimeError("Cannot open OpenGL window")
    if side:
        wx = x + (half if side == "right" else 0) + (half - args.size) // 2
        wy = y + (height - args.size * 9 // 16) // 2
        glfw.set_window_pos(w, wx, wy)
    glfw.make_context_current(w)
    glfw.swap_interval(0)
    m = b.m
    scene = mj.MjvScene(m, maxgeom=3000)
    font = (
        mj.mjtFontScale.mjFONTSCALE_100
        if side and args.size < 1200
        else mj.mjtFontScale.mjFONTSCALE_150
    )
    context = mj.MjrContext(m, font)
    opt = options()
    cams = [camera(b, i) for i in range(max(VIEWS.values()) + 1)]
    view = VIEWS[args.view]
    hand = axis = shell = 0
    keys = set()
    pause = False
    hud = True
    task = getattr(ctrl, "stage", None)
    automatic = False
    request_auto = getattr(args, "auto", False)
    cinch = None
    speed = 2 if task else 1
    msg = ""

    def stop(*args):
        nonlocal automatic
        automatic = False
        keys.clear()
        if ctrl:
            ctrl.stop()

    def key(win, k, scan, action, mods):
        nonlocal view, hand, axis, pause, shell, hud, speed, msg
        if action == glfw.RELEASE:
            keys.discard(k)
            return
        if action != glfw.PRESS:
            return
        nonlocal automatic, cinch, ctrl
        if task == "s7" and not b.finishing and k == glfw.KEY_K and ctrl.phase == "Done" and not ctrl.fault:
            from .closure import validate_holes

            try:
                cinch = validate_holes(b.pad.tail, b.entry)
            except ValueError as exc:
                msg = str(exc)
                return
            glfw.set_window_should_close(win, True)
            return
        if task and k == glfw.KEY_ENTER and not pause:
            if automatic:
                stop()
            elif not keys and not ctrl.fault and ctrl.phase != "Done":
                automatic = True
            return
        if automatic and (k in (340, 344) or k in map(ord, "FDAWSEQGBTYLJIKUOP;NMV")):
            stop()
            return
        if k == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif k in (49, 50, 51):
            hand = min(k - 49, 2 if ctrl else 1)
            stop()
        elif k == glfw.KEY_TAB:
            axis = (axis + 1) % 15
            stop()
        elif k == 32:
            pause = not pause
            stop()
        elif k == 82:
            stop()
            b.reset()
            if task:
                pause = False
            if ctrl:
                if task == "s7" and b.finishing:
                    ctrl = control(b)
                else:
                    ctrl.reset()
            msg = ""
        elif k == 72:
            shell = (shell + 1) % 3
            for s in "LR":
                for part in ("shell_left", "shell_right"):
                    m.geom(s + part).rgba[3] = [1, 0.23, 0][shell]
        elif glfw.KEY_F1 <= k <= glfw.KEY_F5:
            view = k - glfw.KEY_F1
        elif k == glfw.KEY_F6:
            opt.frame = 0 if opt.frame else mj.mjtFrame.mjFRAME_BODY
            opt.sitegroup[4] = int(bool(opt.frame))
        elif k == glfw.KEY_F7:
            view = 5 + min(hand, 1)
        elif k == glfw.KEY_F10:
            view = 7 + min(hand, 1)
            cams[view] = camera(b, view)
        elif k == glfw.KEY_F11:
            view = VIEWS["left"]
        elif k == glfw.KEY_F12:
            view = VIEWS["right"]
        elif k == glfw.KEY_9:
            view = VIEWS["stereo"]
        elif k == glfw.KEY_0:
            view = VIEWS["scope"]
        elif k == 67:
            opt.geomgroup[3] ^= 1
        elif k == glfw.KEY_F8:
            hud = not hud
        elif k == glfw.KEY_F9:
            speed = 3 - speed
        elif ctrl and not pause and k == glfw.KEY_F:
            keys.add(k)
        elif not pause and (
            k in (262, 263, 340, 344) or k in map(ord, "DAWSEQGBTYLJIKUOP;NMV")
        ):
            keys.add(k)

    install_camera_controls(w, m, lambda: cams[view])
    glfw.set_key_callback(w, key)

    def on_focus(window, focused):
        if not focused:
            stop()

    glfw.set_window_focus_callback(w, on_focus)
    directory = ROOT / "runs" / (task or ("s2" if ctrl else "s1")) / str(time.time_ns())
    directory.mkdir(parents=True)
    print(directory, flush=True)
    if s7 and b.pad_kind == "flex":
        (directory / "pad.json").write_text(
            json.dumps(b.pad.soft.cfg, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    if hasattr(b, "fixture"):
        (directory / "fixture.json").write_text(
            json.dumps(b.fixture, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    log = (directory / "events.jsonl").open(
        "w", buffering=1 if task else -1, encoding="utf-8", newline="\n"
    )
    start = tick = time.perf_counter()
    frame_times = []
    last_tick = start
    previous = set()
    old_phase = -1
    frames = 0
    mutex = threading.RLock()
    done = threading.Event()
    errors = []

    def physics():
        nonlocal tick, msg, last_tick, automatic, pause
        try:
            while not done.is_set():
                delay = tick - time.perf_counter()
                if delay > 0:
                    done.wait(delay)
                elif hasattr(b, "advance_task"):
                    time.sleep(0.00025)
                with mutex:
                    if done.is_set():
                        break
                    now = time.perf_counter()
                    if now - tick > 0.1:
                        stop()
                        tick = now
                        msg = "Frame delay - input cleared"
                    if hasattr(b, "advance_task"):
                        # Keep the simulated step fixed, yielding to input when contact
                        # solves take longer than one wall-clock control interval.
                        tick = max(tick, now)
                    while tick <= now:
                        tick += 0.01
                        # Finish the bounded stop while paused. Resume never
                        # consumes a queued increment from before the pause.
                        if pause and (
                            not ctrl or not (ctrl.c.prev.any() or ctrl.vel.any())
                        ):
                            continue
                        if ctrl:
                            if task == "s7" and not (
                                keys or automatic or ctrl.vel.any() or ctrl.c.prev.any()
                            ):
                                # Hold simulation time at rest. No prolonged creep
                                # of a preloaded grasp while inspecting the scene.
                                continue
                            if (s7 and b.finishing and ctrl.phase == "Done"
                                    and not hasattr(ctrl,"mech")):
                                continue
                            if getattr(ctrl, "pending", False):
                                continue
                            before = time.perf_counter()
                            msg = ctrl.update({70} if automatic else keys, hand, speed)
                            if task and (
                                ctrl.fault or (ctrl.preparing and ctrl.phase == "Done"
                                    and not (s7 and b.finishing and not hasattr(ctrl,"mech")))
                            ):
                                stop()
                                pause = True
                            elif automatic and msg:
                                stop()
                            print(
                                json.dumps(
                                    dict(
                                        auto=automatic,
                                        task=ctrl.telemetry()
                                        if hasattr(ctrl, "telemetry")
                                        else None,
                                        t=before - start,
                                        dt=before - last_tick,
                                        sim=b.d.time,
                                        q=b.observe().tolist(),
                                        cmd=ctrl.c.prev.tolist(),
                                        preparing=ctrl.preparing,
                                        ready=ctrl.ready,
                                        msg=msg,
                                        diag=ctrl.c.diag,
                                        target=[
                                            g[:3, 3].tolist()
                                            for g in getattr(ctrl, "targets", [])
                                        ],
                                        actual=[
                                            b.d.site(side + "tcp").xpos.tolist()
                                            for side in "LR"
                                        ],
                                    )
                                ),
                                file=log,
                            )
                            last_tick = before
                            continue
                        sign = int(262 in keys) - int(263 in keys)
                        dq = np.zeros((2, 11))
                        if axis < 11:
                            dq[hand, axis] = (
                                sign * speed * (0.009 if axis == 6 else 0.19)
                            )
                        else:
                            b.d.qpos[b.disks[hand, axis - 11]] += 0.005 * sign * speed
                            if sign:
                                mj.mj_forward(m, b.d)
                        dq[hand, 10] += 0.2 * (int(71 in keys) - int(66 in keys))
                        for _ in range(5):
                            msg = b.step(dq)
                            if msg:
                                break
        except BaseException as e:
            errors.append(e)
            done.set()

    worker = threading.Thread(target=physics)
    worker.start()
    try:
        while not glfw.window_should_close(w):
            if errors:
                raise errors[0]
            with mutex:
                glfw.poll_events()
            now = time.perf_counter()
            if args.seconds and now - start >= args.seconds:
                break
            phase = int((now - start) / 62)
            if args.benchmark:
                if phase != old_phase:
                    old_phase = phase
                    view = 4 if phase == 0 else 0
                    opt.frame = mj.mjtFrame.mjFRAME_BODY if phase == 2 else 0
                    opt.sitegroup[4] = int(phase == 2)
                cycle = int((now - start) * 2) % 8
                keys = set([{68}, {}, {65}, {}, {71}, {}, {66}, {}][cycle])
            if previous != keys:
                print(
                    json.dumps(dict(input_s=now - start, keys=sorted(keys), hand=hand)),
                    file=log,
                )
                previous = keys.copy()
            width, height = glfw.get_framebuffer_size(w)
            if min(width, height) <= 0:
                time.sleep(0.02)
                continue
            full = mj.MjrRect(0, 0, width, height)
            pair_view = view == VIEWS["stereo"]
            rect = viewport(m, cams[view], width, height, pair_view)
            fixed = cams[view].type == mj.mjtCamera.mjCAMERA_FIXED
            if fixed:
                mj.mjr_rectangle(full, 0.065, 0.08, 0.10, 1)
            with mutex:
                if (s7 and b.finishing and ctrl.phase=="Done" and not ctrl.fault
                        and not hasattr(ctrl,"mech") and not pause):
                    from teleoperation.finish import Finish
                    from simulation.tie import from_running
                    try:
                        images = sensor_images(b, cams, scene, context)
                        ctrl = Finish(b, ctrl.c, from_running(b), images)
                        ctrl.mech.warm_contact()
                        ctrl.status = "Acquire | RGB views " + str(ctrl.views)
                        tick = time.perf_counter()
                    except (ValueError, RuntimeError) as exc:
                        msg = ctrl.fault = str(exc)
                        stop()
                        pause = True
                if getattr(ctrl, "pending", False) and not pause:
                    from perception.frame import capture

                    ctrl.receive(capture(ctrl, sensor_images(b, cams, scene, context)))
                    # A synchronous exposure explicitly holds the stopped robot.
                    tick = time.perf_counter()
                    if ctrl.fault:
                        msg = ctrl.fault
                        pause = True
                        stop()
                mj.mjv_updateScene(
                    m, b.d, opt, None, cams[view], mj.mjtCatBit.mjCAT_ALL, scene
                )
                optics(m, cams[view], scene)
                if pair_view:
                    side_by_side(b, scene)
                draw_time = b.d.time
                draw_q = b.observe()
                if task == "s7":
                    held = b.contacts.copy()
                counts = jaws.counts(b) if jaws and fixed and hud else None
                disks = b.d.qpos[b.disks].copy()
                if ctrl and opt.frame and hasattr(ctrl, "targets"):
                    overlay = [
                        tuple(
                            b.d.site(s + n).xpos.copy()
                            for n in ("port", "rod0", "rod1")
                        )
                        + (ctrl.targets[i][:3, 3].copy(),)
                        for i, s in enumerate("LR")
                    ]
                else:
                    overlay = []
            if view >= 4:
                scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            else:
                scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
            if overlay:
                for p, a, end, target in overlay:
                    u = end - a
                    for pos, color in [
                        (a + u * ((p - a) @ u / (u @ u)), [0.9, 0.2, 0.1, 1]),
                        (target, [0.1, 0.9, 0.7, 0.8]),
                    ]:
                        mj.mjv_initGeom(
                            scene.geoms[scene.ngeom],
                            mj.mjtGeom.mjGEOM_SPHERE,
                            np.ones(3) * 0.0015,
                            pos,
                            np.eye(3).ravel(),
                            np.array(color, dtype=np.float32),
                        )
                        scene.ngeom += 1
            mj.mjr_render(rect, scene, context)
            if hud or msg:
                val = (
                    draw_q[min(1, hand), axis] if axis < 11 else disks[hand, axis - 11]
                )
                name = [
                    "UR1",
                    "UR2",
                    "UR3",
                    "UR4",
                    "UR5",
                    "UR6",
                    "Insertion",
                    "Roll",
                    "Pitch",
                    "Yaw",
                    "Grip",
                    "Disk1",
                    "Disk2",
                    "Disk3",
                    "Disk4",
                ][axis]
                state = ["L hand UR5", "R hand UR5e", "Both"][hand]
                if ctrl and ctrl.preparing:
                    state = "Bimanual"
                if counts is not None and task != "s7":
                    hint = f"Visible tips    UR5 {counts[0]}/2    UR5e {counts[1]}/2"
                    if hasattr(ctrl, "hint"):
                        hint += (
                            "    "
                            + ctrl.hint
                            + "    Enter "
                            + ("stop" if automatic else "auto")
                        )
                    elif not pause:
                        hint += "     Hold F to frame both arms   |   Release to brake"
                    mj.mjr_overlay(
                        0, mj.mjtGridPos.mjGRID_TOPLEFT, full, hint, "", context
                    )
                if task == "s7":
                    mask = int(held[0]) + 2 * int(held[1])
                    state = ["Released", "UR5 holds", "UR5e holds", "Both hold"][mask]
                    if hasattr(ctrl, "mech"):
                        state = "S8 / thread contact"
                    names = ("UR5 (L hand)", "UR5e (R hand)")
                    meter = ""
                    if b.thread is not None:
                        with mutex:
                            if hasattr(ctrl, "mech"):
                                loads = 1000 * ctrl.sensors[:, :2].min(axis=1)
                                meter = f"\nBilateral grip   L {loads[0]:.2f} mN   R {loads[1]:.2f} mN"
                            else:
                                meter = f"\nTail tension {1000 * b.pad.tension:.3f} mN    Reserve {1000 * b.thread.available:.1f} mm"
                    mj.mjr_overlay(
                        0,
                        mj.mjtGridPos.mjGRID_TOPLEFT,
                        full,
                        ("S8   420006  |  continuous  |  contact forces" if hasattr(ctrl,"mech")
                         else f"S7   {names[b.driver]} drives    |    {names[1 - b.driver]} draws and returns")
                        + (
                            ("\nR reset     Esc exit" if b.finishing else "\nK  unload needle and start S8 feeder test    R reset")
                            if ctrl.phase == "Done"
                            else "\nEnter auto/stop    F hold    Space pause    R reset    F5 pad    9 stereo"
                        )
                        + meter,
                        "",
                        context,
                    )
                status = (
                    ctrl.status
                    if ctrl
                    else f"{name} {val:.4f} " + ("m" if axis == 6 else "rad")
                )
                label = {
                    VIEWS["left"]: "Native L   ",
                    VIEWS["right"]: "Native R   ",
                    VIEWS["stereo"]: "Native L | R   ",
                }.get(view, "")
                line = (
                    f"{label}{state}   {status}   x{speed}   provisional   "
                    + ("PAUSED" if pause else "")
                    + "  "
                    + msg
                )
                if task:
                    line = ("AUTO   " if automatic else "") + line
                    if ctrl.phase == "Done" or ctrl.fault:
                        line += "\nR reset   |   Esc exit"
                    elif pause:
                        line += "\nSpace resume   |   Enter auto   |   R reset"
                if view in (0, 4) and not msg and not opt.frame:
                    line += "    0 Mount   9 Native L | R   F11/F12 L/R"
                if ctrl and opt.frame:
                    info = ctrl.c.diag
                    gap, pair = info.get("distance", (0.0, "idle"))
                    mins = np.minimum(
                        draw_q[:, :9] - b.limits[:, :9, 0],
                        b.limits[:, :9, 1] - draw_q[:, :9],
                    )
                    line += f"\n{info.get('status', 'idle')}  sigma {info.get('sigma', 0):.5f}  nearest {pair}  {1000 * gap:.3f} mm"
                    for k, (port, a, end, target) in enumerate(overlay):
                        u = end - a
                        drift = np.linalg.norm(
                            a + u * ((port - a) @ u / (u @ u)) - port
                        )
                        line += f"\n{'LR'[k]} RCM {drift * 1000:.5f} mm    insertion margin {mins[k, 6] * 1e3:.2f} mm   grip {draw_q[k, 10]:.3f} rad"
                mj.mjr_overlay(
                    0, mj.mjtGridPos.mjGRID_BOTTOMLEFT, full, line, "", context
                )
            if frames == 10:
                rgb = np.empty((height, width, 3), np.uint8)
                mj.mjr_readPixels(rgb, None, full, context)
                Image.fromarray(rgb[::-1]).save(directory / "window.png")
            glfw.swap_buffers(w)
            frames += 1
            if request_auto and glfw.get_window_attrib(w, glfw.FOCUSED):
                with mutex:
                    request_auto = False
                    if not keys and not pause and not ctrl.fault:
                        automatic = True
                        tick = time.perf_counter()
            frame_times.append(
                (time.perf_counter() - start, draw_time, view, int(opt.frame))
            )
            time.sleep(max(0, 1 / 90 - (time.perf_counter() - now)))
    finally:
        done.set()
        worker.join()
        log.close()
        np.save(directory / "frames.npy", frame_times)
        print(
            "frames",
            frames,
            "elapsed",
            time.perf_counter() - start,
            "status",
            msg,
            "q",
            b.observe(),
        )
        context.free()
        glfw.destroy_window(w)
        glfw.terminate()
    if cinch is not None:
        from teleoperation.tie import resume

        np.save(directory / "channels.npy", cinch)
        resume(cinch, pad=b.pad_kind)


if __name__ == "__main__":
    run()
