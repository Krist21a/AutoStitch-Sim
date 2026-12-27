"""Standalone local HTML review of one raw trace with synchronized stereo snapshots."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .audit import audit

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>AutoStitch · 单针试验复核</title>
<style>
body{background:#10191e;color:#e2ebea;margin:0 auto;max-width:1140px;padding:20px;font:15px/1.6 system-ui,sans-serif}
header,nav,.stats{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
h1{font-size:24px;letter-spacing:.02em;margin:0}
small,footer{color:#a3babf;font-size:13px} strong{color:#72dfc8}
figure{margin:12px 0 6px}
img{display:block;width:100%;border-radius:8px;aspect-ratio:2.25}
button,select{background:#253941;border:1px solid #476068;color:white;font:inherit;padding:5px 10px;border-radius:6px;cursor:pointer}
nav{justify-content:start}output{margin-left:auto;font-variant-numeric:tabular-nums}
input{min-width:120px;flex:1;accent-color:#7fdfce}
.stats{margin:16px 0;padding:12px 16px;background:#1c2a31;border-radius:7px}
.stats b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
svg{width:100%;display:block;margin:8px 0;background:#152329;border-radius:8px}
footer{padding:12px 0}#detail{font-variant-numeric:tabular-nums}
</style></head>
<body><header><h1>AutoStitch · 单针试验复核</h1><small id="case"></small></header>
<div class="stats" id="stats"></div>
<figure><img id="view" alt="当前选中控制周期的左眼与右眼仿真 RGB 原图"></figure>
<nav><button id="prev">上一步</button><select id="which" aria-label="双目关键帧"></select><button id="next">下一步</button>
<input type="range" aria-label="按拍摄时刻选择关键帧" id="time" min="0" step="1"><output id="stamp"></output></nav>
<p id="detail"></p><div id="plot"></div><p id="events"></p>
<footer>仅供仿真复核 · 操作者左手 UR5，右手 UR5e。双目图按实际拍摄周期切换，曲线覆盖全部仿真采样点。虚拟接触和膜材料参数未经实物辨识。图线显示的是每把钳两片钳叶的较小法向载荷、两层膜的阻力和缝线张力。</footer>
<script>
const rec=DATA;
const get=id=>document.getElementById(id), fmt=(n,d=3)=>Number(n).toFixed(d);
const n=rec.curves[0].length;
get("case").textContent=rec.name+" · "+rec.seed+" · "+(rec.check.passed?"独立核验通过":"未通过独立核验");
for (const [k,v] of rec.stats) {
 const div=document.createElement('div'),b=document.createElement('b');div.textContent=k;b.textContent=v;div.append(b);get('stats').append(div);
}
const colors=["#82ead3","#f9bf76","#fe8188","#b3b0ff","#79ccff"];
let svg='<svg viewBox="0 0 1100 295" role="img" aria-label="仿真载荷和穿膜阻力时间图">';
for(let g=0;g<3;g++){
 const set=[[0,1],[2,3],[4]][g], peak=Math.max(.001,...set.map(k=>Math.max(...rec.curves[k])));
 const y=84+g*90;
 svg+='<path d="M145 '+y+'h930" stroke="#476069"/>';
 set.forEach((k,j)=>{
  const pts=rec.curves[k].map((v,i)=>fmt(145+930*i/(n-1),2)+','+fmt(y-69*v/peak,2)).join(' ');
  svg+='<polyline points="'+pts+'" stroke="'+colors[k]+'" fill="none" stroke-width="1.4"/>';
  svg+='<text x="12" y="'+(y-45+j*20)+'" font-size="14" fill="'+colors[k]+'">'+["左钳 N","右钳 N","第一层 mN","第二层 mN","缝线 mN"][k]+'</text>';
 });
 svg+='<text x="12" y="'+y+'" font-size="13" fill="#adc0c3">峰值 '+fmt(peak)+'</text>';
}
svg+='<path id="cursor" stroke="#f3f6f0" d="M0 8v260"/><text x="144" y="286" fill="#adc0c3" font-size="12">0 s</text><text x="1075" y="286" text-anchor="end" fill="#adc0c3" font-size="12">'+fmt(rec.seconds,2)+' s</text></svg>';
get("plot").innerHTML=svg;
const frames=rec.frames,slider=get("time"),sel=get("which");
frames.forEach((v,i)=>sel.add(new Option((i+1)+" · "+v.title,i)));
slider.max=frames.length-1;
function show(i){
 i=Math.max(0,Math.min(frames.length-1,Number(i)));
 slider.value=i;sel.value=i;
 const f=frames[i];get("view").src="data:image/png;base64,"+f.img;
 get("cursor").setAttribute("transform","translate("+(145+930*f.step/(n-1))+" 0)");
 get("stamp").textContent=fmt(f.t,2)+" s  ·  #"+f.step;
 get("detail").textContent="左钳 "+fmt(rec.curves[0][f.step])+" N　右钳 "+fmt(rec.curves[1][f.step])+" N　机械间距 "+fmt(f.gap)+" mm　穿孔 "+f.holes+"/2　留线 "+f.thread+"/2";
}
slider.oninput=sel.onchange=e=>show(e.target.value);
get("prev").onclick=()=>show(+slider.value-1);get("next").onclick=()=>show(+slider.value+1);
get("events").textContent=(rec.check.events||[]).map((v,i)=>"第 "+(i+1)+" 层　穿孔 "+fmt((v.puncture_step+1)*.01,2)+" s，针尾越过 "+fmt((v.tail_step+1)*.01,2)+" s").join("　　 ");
show(frames.findIndex(f=>f.phase==="Receive"));
</script></body></html>"""


def review(path, out):
    check = audit(path)
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    rows = list(map(json.loads, (path / "steps.jsonl").open(encoding="utf-8")))
    if result["stage"] not in ("s5", "s6"):
        raise ValueError("requires a coupon run")
    labels = {
        "Rise": "抬起",
        "Line up": "左手对位",
        "Lower L": "左手接近",
        "Pinch L": "取针",
        "Lift L": "离架",
        "Visual aim": "双目测量",
        "Drive": "穿膜",
        "Line up R": "右手对位",
        "Lower R": "右手接近",
        "Receive": "双手接针",
        "Let go L": "左手释放",
        "Lift clear": "左手撤离",
        "Draw": "引线",
    }
    frames = []
    for pic in sorted(path.glob("[0-9]*-*.png")):
        step = int(pic.name.split("-")[0])
        row = rows[step]
        phase = row["command_phase"]
        mat = row["material"]
        frames.append(
            dict(
                phase=phase,
                title=labels.get(phase, phase) if step else "初始状态",
                step=step,
                t=row["sim_s"],
                gap=row["gap_mm"],
                holes=sum(mat["punctures"]),
                thread=sum(mat["threaded"]),
                img=base64.b64encode(pic.read_bytes()).decode("ascii"),
            )
        )
    holes = result.get("hole_errors_mm")
    curves = np.array(
        [
            [
                min(row["load_n"][:2]),
                min(row["load_n"][2:]),
                *row["material"]["resistance_mN"],
                row["material"]["tension_mN"],
            ]
            for row in rows
        ]
    ).T
    stats = [
        ["仿真用时", f"{result['sim_s']:.2f} s"],
        ["最小机械间距", f"{result['min_gap_mm']:.3f} mm"],
        [
            "两层孔位偏差",
            " / ".join(f"{e:.3f}" for e in holes) + " mm" if holes else "未完成",
        ],
        ["最大膜位移", f"{result['final']['material']['peak_deflection_mm']:.3f} mm"],
    ]
    data = dict(
        name=path.name,
        seed=result["seed"],
        seconds=result["sim_s"],
        curves=curves.round(7).tolist(),
        frames=frames,
        stats=stats,
        check=check,
    )
    with out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(
            PAGE.replace(
                "DATA",
                json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
                    "<", r"\u003c"
                ),
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    review(args.directory, args.out)
