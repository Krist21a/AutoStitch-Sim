"""Interactive contact experiment and synchronized stereo export."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import glfw
import numpy as np
from OpenGL import GL as gl
from PIL import Image, ImageDraw

from evaluation.suture_movie import GRAY, MINT, WHITE, font
from evaluation.tie import STRIDE
from simulation.closure import holes_from_run, validate_holes
from simulation.sources import PORTABLE, ROOT, sha
from simulation.tie import DROP, DT, END, PULL, Tie
from simulation.tie_view import Patch
from simulation.flex_tie import FlexTie

W, H = 1600, 900
DEFAULT = ROOT / "runs/installed/right"


def stage(t, stress):
    for end, name in (
        (3.6, "拉紧三针"),
        (4.1, "移动线端"),
        (7.1, "第一次绕线"),
        (9.6, "对拉收紧"),
        (11.1, "调整线端"),
        (13.1, "第二次绕线"),
        (15.3, "反向对拉"),
        (16.5, "松开两端"),
    ):
        if t <= end:
            return name
    if stress and t <= 18.5:
        return "向外加载"
    return "自由回弹"


def labels(t, gaps, T, contact, stress, source, zoom, run, export, fault):
    bar = Image.new("RGB", (1600, 210), "#101e2a")
    d = ImageDraw.Draw(bar)

    def text(x, y, s, size=23, color=WHITE, bold=False, anchor="lm"):
        d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)

    text(24, 32, "S8    /    缝线与垫面接触", 30, MINT, True)
    text(474, 32, stage(t, stress), 28, WHITE, True)
    text(799, 32, f"{t:05.2f} s", 26)
    text(
        1576,
        32,
        ("离线仿真回放" if export else "物理仿真运行中" if run else "已暂停")
        + "    ·    "
        + source,
        21,
        GRAY,
        False,
        "rm",
    )
    for k, eye in enumerate(("左眼", "右眼")):
        x = 24 + 800 * k
        text(x, 80, eye + f"    /    原始方向    {zoom:.1f}×", 20, GRAY)
        text(
            x + 743,
            80,
            "青色与橙色标记送线夹" if t <= PULL + DROP else "已释放两端",
            20,
            MINT,
            False,
            "rm",
        )
    text(
        24,
        134,
        "三个截面的开口     "
        + "   /   ".join(f"{g:.2f}" for g in 1000 * gaps)
        + "   mm",
        23,
        WHITE,
        True,
    )
    text(709, 134, f"通道张力    {1000 * T:.2f} mN", 22)
    text(1103, 134, f"线端间接触对    {int(contact)}", 21)
    text(1576, 134, "外载试验" if stress else "无外载", 21, MINT, False, "rm")
    if fault:
        text(24, 182, "已停止    " + fault, 20, "#ffb479")
    elif export:
        text(
            24,
            182,
            "仿真假设    /    送线夹控制线端，两段绕线靠线间接触和摩擦维持。通道与跨针段采用简化模型。",
            19,
            GRAY,
        )
    else:
        text(
            24,
            182,
            "Enter 开始或暂停       N 单步       R 复位       T 切换外载并复位       滚轮缩放       Esc 退出",
            19,
            GRAY,
        )
    return bar


def overlay(picture, x, y, width, height):
    strip = picture.resize((width, height), Image.Resampling.BILINEAR)
    gl.glWindowPos2i(x, y)
    gl.glDrawPixels(
        width,
        height,
        gl.GL_RGB,
        gl.GL_UNSIGNED_BYTE,
        np.ascontiguousarray(np.asarray(strip)[::-1]),
    )


def render(window, patch, data, info, zoom, run=False, export=False, fault=""):
    width, height = glfw.get_framebuffer_size(window)
    if not min(width, height):
        return
    scale = min(width / W, height / H)
    w, h = round(W * scale), round(H * scale)
    x, y = (width - w) // 2, (height - h) // 2
    t = data["ticks"] * DT
    patch.prepare(
        data["p"],
        data["n"],
        data["port"],
        data["u"],
        t <= PULL + DROP,
        data.get("nodes"),
    )
    gl.glClearColor(0.063, 0.118, 0.165, 1.0)
    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
    for k in (0, 1):
        patch.render(
            k,
            (
                x + round((13 + 800 * k) * scale),
                y + round(109 * scale),
                round(774 * scale),
                round(688 * scale),
            ),
            zoom,
        )
    gl.glDisable(gl.GL_DEPTH_TEST)
    gl.glDisable(gl.GL_LIGHTING)
    gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
    desc = "S7 三针过孔" if info["s7_result_sha256"] else "标称三针过孔"
    if patch.soft is not None:
        desc += " · 三维软垫"
    bar = labels(
        t,
        data["gap"],
        data["stat"][1],
        data["stat"][2],
        info["params"]["external_n"],
        desc,
        zoom,
        run,
        export,
        fault,
    )
    overlay(
        bar.crop((0, 0, 1600, 102)),
        x,
        y + h - round(102 * scale),
        w,
        round(102 * scale),
    )
    overlay(bar.crop((0, 102, 1600, 210)), x, y, w, round(108 * scale))


def target(samples):
    # Hidden GLX windows may have no drawable backing store.
    fbo = gl.glGenFramebuffers(1)
    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, fbo)
    for channel, format_ in (
        (gl.GL_COLOR_ATTACHMENT0, gl.GL_RGBA8),
        (gl.GL_DEPTH_ATTACHMENT, gl.GL_DEPTH_COMPONENT24),
    ):
        buffer = gl.glGenRenderbuffers(1)
        gl.glBindRenderbuffer(gl.GL_RENDERBUFFER, buffer)
        gl.glRenderbufferStorageMultisample(gl.GL_RENDERBUFFER, samples, format_, W, H)
        gl.glFramebufferRenderbuffer(
            gl.GL_FRAMEBUFFER, channel, gl.GL_RENDERBUFFER, buffer
        )
    if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) != gl.GL_FRAMEBUFFER_COMPLETE:
        raise RuntimeError("No offscreen framebuffer")
    return fbo


def export_movie(window, folder, preview):
    info = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    if not info["complete"] or sha(folder / "state.npz") != info["state_sha256"]:
        raise ValueError("Only completed trials can be exported")
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if not (
        audit["completed"]
        and audit["release_verified"]
        and not audit["fault"]
        and min(
            audit["min_saved_self_gap_mm"],
            audit["min_saved_surface_gap_mm"],
            audit["min_substep_candidate_gap_mm"],
        )
        >= 0
    ):
        raise ValueError("Cannot export an incomplete or intersecting thread as a demo")
    if glfw.get_framebuffer_size(window) != (W, H):
        raise RuntimeError("Unexpected film size")
    with np.load(folder / "state.npz") as f:
        a = {k: f[k] for k in f}
    if info.get("pad") == "flex":
        if not audit.get("passed"):
            raise ValueError("Flex audit required before export")
        patch = Patch(FlexTie(a["h"]))
        if patch.soft.cfg != info["flex"]:
            raise ValueError("Changed pad configuration")
    else:
        patch = Patch(Tie(a["h"]))
    msaa = target(4)
    single = target(0)
    rate = 1 / (info["stride"] * info["dt_s"])
    writer = None
    if not preview:
        writer = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-s",
                f"{W}x{H}",
                "-pix_fmt",
                "rgb24",
                "-framerate",
                str(rate),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(folder / "demo.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in range(len(a["ticks"])):
            still = i in (0, 120, 242, 310, 430, 510, len(a["ticks"]) - 1)
            if preview and not still:
                continue
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, msaa)
            render(
                window,
                patch,
                {
                    k: v[i]
                    for k, v in a.items()
                    if k not in ("h", "lip", "physics_ms", "pad_checks")
                },
                info,
                2.1,
                export=True,
            )
            gl.glBindFramebuffer(gl.GL_DRAW_FRAMEBUFFER, single)
            gl.glBlitFramebuffer(
                0, 0, W, H, 0, 0, W, H, gl.GL_COLOR_BUFFER_BIT, gl.GL_NEAREST
            )
            gl.glBindFramebuffer(gl.GL_READ_FRAMEBUFFER, single)
            rgb = gl.glReadPixels(0, 0, W, H, gl.GL_RGB, gl.GL_UNSIGNED_BYTE)
            frame = np.ascontiguousarray(
                np.frombuffer(rgb, np.uint8).reshape(H, W, 3)[::-1]
            )
            if frame[120:760:16, ::16].std() < 8:
                raise RuntimeError("Empty contact view")
            if still:
                Image.fromarray(frame).save(folder / f"stereo-{i}.png")
            if writer:
                writer.stdin.write(frame.tobytes())
            if i % 100 == 0:
                print(i, flush=True)
            glfw.poll_events()
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Movie export failed")


def interactive(window, args, live=None):
    if live is None and args.from_run is None and PORTABLE:
        from simulation.portable import arrays

        live = validate_holes(arrays("right_holes")[0], entry=0)
    holes = holes_from_run(args.from_run) if live is None else live
    load = args.stress

    def reset():
        kind = FlexTie if args.pad == "flex" else Tie
        return kind(
            holes,
            mu=args.mu,
            stress=0.004 if load else 0.0,
            turn=args.turn,
            iters=args.iterations,
            cinch=args.cinch_mn * 0.001,
        )

    b = reset()
    patch = Patch(b)
    zoom = 2.1
    running = args.auto
    fault = ""
    dirty = True
    once = False

    def key(win, key, scan, action, mods):
        nonlocal running, b, dirty, load, fault, once
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        if key in (glfw.KEY_R, glfw.KEY_T):
            if key == glfw.KEY_T:
                load = not load
            b = reset()
            running, once, fault = False, False, ""
        if key in (glfw.KEY_ENTER, glfw.KEY_SPACE):
            running = not running
        if key == glfw.KEY_N:
            running, once = False, True
        dirty = True

    def scroll(win, dx, dy):
        nonlocal zoom, dirty
        zoom = np.clip(zoom * 1.1**dy, 1.6, 8.0)
        dirty = True

    def repaint(*_):
        nonlocal dirty
        dirty = True

    glfw.set_key_callback(window, key)
    glfw.set_scroll_callback(window, scroll)
    glfw.set_framebuffer_size_callback(window, repaint)
    glfw.set_window_refresh_callback(window, repaint)
    start = time.monotonic()
    times = []
    trace = getattr(args, "timing", None)
    if trace is not None:
        trace.mkdir(parents=True, exist_ok=False)
    while not glfw.window_should_close(window):
        frame_start = time.perf_counter()
        stepping = (running or once) and not fault
        limit = round((20.25 if load else END) / DT)
        if (running or once) and not fault and b.ticks < limit:
            try:
                # Equal physics duration for A/B window timing. A manual
                # single-step still advances one 30 ms recording interval.
                count = (
                    STRIDE
                    if once
                    else (
                        b.interval if args.pad == "flex" else (20 if trace else STRIDE)
                    )
                )
                b.checked_advance(min(count, limit - b.ticks))
            except (ValueError, RuntimeError) as e:
                fault = str(e)
                print(f"Stopped after {b.ticks} valid steps: {fault}", flush=True)
            dirty = True
            once = False
        if b.ticks >= limit or fault:
            running = False
        if dirty:
            info = dict(
                params=dict(external_n=load),
                s7_result_sha256=bool(args.from_run) or live is not None,
            )
            data = dict(
                ticks=b.ticks,
                p=b.p,
                n=b.n,
                port=b.port,
                u=b.u,
                gap=b.gap(),
                stat=b.stat,
                nodes=b.soft.nodes if args.pad == "flex" else None,
            )
            render(window, patch, data, info, zoom, running, fault=fault)
            if trace is not None and len(times) == 10:
                width, height = glfw.get_framebuffer_size(window)
                pixels = gl.glReadPixels(
                    0, 0, width, height, gl.GL_RGB, gl.GL_UNSIGNED_BYTE
                )
                Image.frombytes("RGB", (width, height), pixels).transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                ).save(trace / "window.png")
            glfw.swap_buffers(window)
            if trace is not None and stepping:
                times.append((b.ticks, 1000 * (time.perf_counter() - frame_start)))
            dirty = False
        if args.seconds and time.monotonic() - start >= args.seconds:
            break
        if running:
            glfw.poll_events()
        else:
            glfw.wait_events_timeout(0.1)
    if trace is not None:
        (trace / "frames.json").write_text(
            json.dumps(
                dict(
                    pad=args.pad,
                    fault=fault,
                    frames=times,
                    elapsed_s=time.monotonic() - start,
                )
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print("ticks", b.ticks, "gap_mm", b.gap() * 1000, "fault", fault, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-run",
        type=Path,
        default=DEFAULT if not PORTABLE and DEFAULT.is_dir() else None,
    )
    parser.add_argument("--export", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--mu", type=float, default=0.4)
    parser.add_argument(
        "--cinch-mn", type=float, choices=(1.0, 2.0, 4.0, 6.0, 8.0), default=1.0
    )
    parser.add_argument("--turn", type=float, choices=(-3.0, -5.0, 3.0), default=-3.0)
    parser.add_argument("--iterations", type=int, choices=(36, 54, 72), default=36)
    parser.add_argument("--pad", choices=("original", "flex"), default="original")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument(
        "--timing", type=Path, help="Save interactive frame timings to a new folder"
    )
    launch(parser.parse_args())


def resume(holes, pad="original"):
    launch(
        argparse.Namespace(
            seconds=0,
            pad=pad,
            mu=0.40,
            turn=-3.0,
            iterations=36,
            cinch_mn=1.0,
            stress=False,
            auto=False,
            export=None,
            from_run=None,
        ),
        holes,
    )


def launch(args, live=None):
    if not glfw.init():
        raise RuntimeError("Desktop OpenGL required")
    try:
        glfw.window_hint(glfw.VISIBLE, not args.export)
        glfw.window_hint(glfw.SAMPLES, 4)
        size = (W, H) if args.export else (1280, 720)
        window = glfw.create_window(
            *size, "AutoStitch | S8 contact | " + args.pad, None, None
        )
        if not window:
            raise RuntimeError("Failed to create GL window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        if args.export:
            export_movie(window, args.export, args.preview)
        else:
            interactive(window, args, live)
    finally:
        glfw.terminate()


if __name__ == "__main__":
    main()
