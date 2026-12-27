"""Local comparison of paired videos and measured changes in aperture."""

import argparse
import json
from html import escape
from pathlib import Path

import numpy as np


def plot(folder, label):
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    cfg = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
    with np.load(folder / "state.npz") as z:
        ts = z["ticks"] * cfg["dt_s"]
        widths = z["gap"] * 1000
    left = 64
    bottom = 282
    scale = 43
    svg = []

    def x(t):
        return left + scale * t

    for g in range(0, 11, 2):
        y = bottom - g * 23
        svg.append(
            f'<path d="M64 {y}H950" stroke="#345061"/><text x="40" y="{y + 5}" text-anchor="end">{g}</text>'
        )
    for t in [0, 3, 6, 9, 12, 15, 18, 20]:
        svg.append(f'<text x="{x(t)}" y="309" text-anchor="middle">{t}</text>')
    if cfg["params"]["external_n"]:
        svg.append(
            f'<rect x="{x(16.5)}" y="52" width="{2 * scale}" height="230" fill="#ff935d" opacity=".18"/>'
        )
    svg.append(
        f'<path d="M{x(15.3)} 52V282" stroke="#c1d4e2" stroke-dasharray="5 4"/><text x="{x(15.3) - 8}" y="39" text-anchor="end">松手</text>'
    )
    for i, color in enumerate(("#72e9ce", "#7cb8ff", "#ffb672")):
        points = " ".join(
            f"{x(t):.2f},{bottom - 23 * y:.2f}"
            for t, y in zip(ts, widths[:, i], strict=True)
        )
        svg.append(
            f'<polyline stroke="{color}" fill="none" points="{points}" stroke-width="2.5"/>'
        )
    note = (
        "线端抽出，试验中止"
        if audit["fault"] == "Thread fully withdrawn"
        else "记录结束"
    )
    last = "、".join(f"{v:.2f}" for v in widths[-1])
    return f"""<article><h3>{escape(label)}</h3><svg viewBox="0 0 990 325" aria-label="三个切口截面的开口随时间变化"><text x="21" y="28">mm</text><text x="966" y="309">s</text>{"".join(svg)}</svg>
    <p>{note}于 {ts[-1]:.2f} s。三个截面最后测得 {last} mm。</p></article>"""


def build(folder):
    charts = plot(folder / "tie", "无外载 · 松手后保持 2.4 秒")
    if (folder / "contact-stress/audit.json").exists():
        charts += plot(folder / "contact-stress", "外载试验 · 各截面峰值 4 mN")
    links = []
    for path, label in [
        ("full.mp4", "完整视频"),
        ("right/review.html", "UR5e 穿针 · 逐针检查"),
        ("left/review.html", "UR5 穿针 · 逐针检查"),
        ("tie/demo.mp4", "单看拉紧与绕线"),
        ("installation.png", "整机标注"),
        ("right/ownership.png", "夹持与左右眼对照"),
    ]:
        if not (folder / path).is_file():
            raise FileNotFoundError(path)
        links.append(f'<a href="{path}">{label}</a>')
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:; img-src 'self' file:; style-src 'unsafe-inline'">
<title>AutoStitch · 仿真复核</title>
<style>
body{{background:#0d1a25;color:#f3f8fc;max-width:1460px;margin:1.5em auto;padding:0 2%;font:17px/1.6 sans-serif}}
header,nav{{display:flex;flex-wrap:wrap;align-items:center;gap:12px}}
h1,h2{{font-size:1.65em;margin:.4em 0}}h3{{margin:.4em 0}}
em{{font-style:normal;color:#72e9ce}}p{{color:#c2d2dc;margin:.55em 0}}a{{color:#87ebda;text-decoration:none;border:1px solid #3f626e;border-radius:.4em;padding:.28em .68em}}a:hover,a:focus{{color:white;background:#274554}}video{{margin-top:1em;width:100%;max-height:74vh;background:#101e2a}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:1em}}
article{{padding:1em;background:#142839;border-radius:8px}}svg{{width:100%;fill:#cedee8;font-size:20px}}
</style><header><h1><em>AutoStitch</em>　双臂三针与缝线接触</h1></header>
<nav>{"".join(links)}</nav>
<video controls preload="metadata" playsinline poster="right/review-1200.png" src="full.mp4"></video>
<p>原始双目下，画面右侧 UR5e 穿针，左侧 UR5 接针、引线、交回。三针按 4 倍速回放。第二段沿用针尾的 12 个过孔位置，假定卸针并改由送线夹控制两端，按原速回放。</p>
<h2>松手后切口是否重新张开</h2>
<p><em>第一针</em>　<span style="color:#7cb8ff">第二针</span>　<span style="color:#ffb672">第三针</span>　虚线为松手时刻，橙色阴影为外载时段。开口下限 0.65 mm 来自模型限位。</p>
<section>{charts}</section>
<p>这些数据只来自仿真。无外载时的短时闭合无法证明线结承载能力。外载曲线在停机处截止。</p></html>"""
    (folder / "index.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    build(ap.parse_args().folder)
