"""Write a local chapter index with links to the original stereo RGB inputs."""

import argparse
import json
from pathlib import Path

from PIL import Image
from evaluation.suture_movie import FPS, STRIDE


def review(folder):
    audit = json.loads((folder / "audit.json").read_text())
    if not audit["passed"]:
        raise ValueError("Review requires an audited run")
    chapters = {}
    with (folder / "steps.jsonl").open() as f:
        for s in map(json.loads, f):
            chapters.setdefault(s["command_phase"], s["step"])
    buttons = [
        ("Aim R", "视觉对准"),
        ("Drive R", "右手进针"),
        ("Receive L", "左手接针"),
        ("Draw L", "出针引线"),
        ("Aim return", "交回对准"),
        ("Return R", "右手接回"),
        ("Reset R", "右手复位"),
    ]
    body = []
    for record in audit["rows"]:
        i = record["row"]
        before, after = record["tip_before_after_mm"]
        nav = []
        for key, label in buttons:
            seconds = chapters[f"{i} {key}"] / (FPS * STRIDE)
            nav.append(f'<button data-t="{seconds:.3f}">{label}</button>')
        body.append(f"""<article><h2>第 {i} 针</h2><div>{" ".join(nav)}</div>
        <dl><dt>针尖到目标</dt><dd>{before:.3f} → {after:.3f} mm</dd>
        <dt>穿越点最大偏差</dt><dd>{max(record["planned_error_mm"]):.3f} mm</dd>
        <dt>针尾过孔最大偏差</dt><dd>{max(record["tail_error_mm"]):.3f} mm</dd></dl></article>""")
    pairs = []
    obs = json.loads((folder / "observations.json").read_text())
    for m in obs:
        name = f"{m['step']:05}-stereo.png"
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
        with Image.open(folder / name) as pair:
            # Rotate each eye independently. Rotating a combined pair would
            # incorrectly reverse the two sensor identities.
            w, h = pair.width // 2, pair.height
            display = Image.new("RGB", pair.size)
            for k in (0, 1):
                eye = pair.crop((w * k, 0, w * (k + 1), h))
                display.paste(eye.transpose(Image.Transpose.ROTATE_180), (w * k, 0))
            display.save(folder / ("operator-" + name))
        num, phase = m["phase"].split(" ", 1)
        action = {"Aim R": "进针", "Aim return": "回交"}[phase]
        pairs.append(
            f'<option value="./{name}">第 {int(num)} 针 · {action}　'
            f"{(m['step'] + 1) / 100:.2f} s　{len(m['markers'])} 个色标　"
            f"残差 {m['residual_mm']:.3f} mm　重投影 {m['rms_px']:.2f} px</option>"
        )
    html = (
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:; img-src 'self' file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>AutoStitch · 三针仿真复核</title>
<style>
* {box-sizing:border-box}
body {margin:0 auto;max-width:1580px;background:#0c1721;color:#edf5fa;font:16px/1.55 system-ui,sans-serif;padding:1.7vw}
header,nav {display:flex;align-items:center;flex-wrap:wrap;gap:.8em}
header {border-bottom:1px solid #344755;justify-content:space-between;margin-bottom:1.4em}
h1 {font-size:1.4rem;margin:.25em 0 .85em}
h2 {font-size:1.07rem;margin:0 0 .38em;color:#7ce5d4}
main {display:grid;grid-template-columns:minmax(0,2.55fr) minmax(270px,1fr);gap:1.6em}
article {border-top:1px solid #344755;padding:1em 0 .2em}
article:first-child {border:0;padding-top:0}
p,footer,header span {color:#b4c8d8;font-size:.91rem}
footer {border-top:1px solid #344755;margin-top:1em;padding-top:1em}
video {display:block;width:100%;aspect-ratio:16/9;background:#101e2a;margin:0 0 1em}
button {cursor:pointer;border:1px solid #3c5568;background:#192e3e;color:#e5f1fc;font:inherit;font-size:.91rem;border-radius:.45em;padding:.35em .72em;margin:.22em 0}
button.current,button:hover,button:focus {border-color:#7ce5d4;background:#153e43;color:#9cfcec}
details {padding-top:.85em;border-top:1px solid #344755}
summary,a {cursor:pointer;color:#7ce5d4}
select {background:#1a3040;color:#eef6ff;font:inherit;font-size:.91em;padding:.5em;max-width:100%;border:1px solid #456177}
img {display:block;width:100%;height:auto;margin-top:1em}
dl {display:grid;grid-template-columns:auto auto;align-items:baseline;margin:.6em 0;font-size:.9rem}
dt {color:#b4c8d8}
dd {margin:0;text-align:right;font-variant-numeric:tabular-nums;font-weight:550}
@media(max-width:970px){main{display:block} body{padding:16px}}
</style>
<header><h1>AutoStitch　连续三针</h1><span>MuJoCo 离线仿真　/　器械与原场景缝合垫</span></header>
<main><section><video preload="auto" controls playsinline src="./demo.mp4"></video>
<nav>仿真播放速度 <button data-speed=".25">1×</button><button data-speed=".5">2×</button><button data-speed="1" class="current">4×</button>
<button id="back">上一帧</button><button id="next">下一帧</button></nav>
<p>点击动作可跳转。视频内的 4× 为原始导出倍率，末帧保留两秒。主画面是操作者看到的内窥镜左眼，右上为同一时刻的垫面近景。右侧 UR5e 穿针，左侧 UR5 接针引线，再将针交回右侧。</p>
<p>红色标记为针尖，紫色标记为针尾。四个标记条分别显示两手的双钳叶虚拟载荷。针尖到目标取每针首次与末次对准的仿真几何距离。穿越点以规划圆弧与垫面的交点为参照，针尾以针尖实际穿越位置为参照。</p>
<details><summary>查看视觉伺服实际使用的双目图像</summary>
<p>左眼在左，右眼在右。两眼各绕光轴旋转 180° 显示，操作者左手控制 UR5，右手控制 UR5e。点击图片打开未经旋转的传感器原图，原图左右与操作画面相反。</p>
<select aria-label="双目曝光时刻">"""
        + "".join(pairs)
        + """</select>
<a id="raw" target="_blank" rel="noopener"><img alt="同一时刻的双目观测"></a></details>
</section><aside>"""
        + "".join(body)
        + """</aside></main>
<footer>仅限本地仿真复核。使用彩色标记、场景几何和简化的材料与送线模型。此处未做拉紧闭合、打结或实物验证。</footer>
<script>
const v=document.querySelector("video"), actions=[...document.querySelectorAll("[data-t]")];
const exposure=document.querySelector("select"), original=document.getElementById("raw");
exposure.onchange=()=>{original.href=exposure.value;original.firstChild.src=exposure.value.replace("./","./operator-")};
exposure.onchange();
for(const b of actions)b.onclick=()=>{v.currentTime=Number(b.dataset.t);v.play()};
for(const b of document.querySelectorAll("[data-speed]"))b.onclick=()=>{
  document.querySelectorAll("[data-speed]").forEach(c=>c.classList.toggle("current",c===b));
  v.playbackRate=Number(b.dataset.speed);
};
for(const [id,step] of [["back",-1],["next",1]]) document.getElementById(id).onclick=()=>{
 v.pause();v.currentTime=Math.max(0,v.currentTime+step/25)
};
v.ontimeupdate=()=>{
 const now=actions.filter(a=>Number(a.dataset.t)<=v.currentTime+.02).pop();
 actions.forEach(a=>a.classList.toggle("current",a===now))
};
</script></html>"""
    )
    (folder / "review.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    review(parser.parse_args().folder)
