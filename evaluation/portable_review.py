"""Assemble a file:// review from a strict list of audited simulation media."""

import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/INSTALLED_EVIDENCE.json"
VIEWS = """
<nav>
<a href="../index.html">返回总览</a>
<button id="switch" aria-pressed="false">切换到整机与近景</button>
<a href="ownership.png">夹持与双目对照</a>
<a href="external.mp4">单独播放整机视频</a>
</nav>
"""
SWITCH = """
const toggle = document.getElementById("switch");
toggle.onclick = () => {
  const time = v.currentTime, speed = v.playbackRate, playing = !v.paused;
  const external = toggle.getAttribute("aria-pressed") !== "true";
  toggle.disabled = true;
  v.pause();
  v.onloadedmetadata = () => {
    v.currentTime = time;
    v.playbackRate = speed;
    toggle.setAttribute("aria-pressed", String(external));
    toggle.textContent = external ? "切换到原始双目" : "切换到整机与近景";
    toggle.disabled = false;
    if (playing) v.play();
  };
  v.src = external ? "external.mp4" : "demo.mp4";
};
"""
EXTRA = """
<p>选择逐针检查，可在同一时刻切换原始双目与整机近景。整机正面向底座看，左侧绿色为右手 UR5e，右侧蓝色为左手 UR5。双目原始成像方向保持不变。</p>
<nav><a href="right/external.mp4">整机 · UR5e 穿针</a>
<a href="left/external.mp4">整机 · UR5 穿针</a>
<a href="installation-rear.png">背面标注</a>
<a href="left/ownership.png">反向夹持对照</a>
<a href="tie/stereo-590.png">松手后双目</a></nav>
"""


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.times = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src", "poster") or (tag == "option" and key == "value"):
                self.links.append(value)
            if key == "data-t":
                self.times.append(float(value))


def check(folder):
    folder = folder.resolve()
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    for rel, key in (("full.mp4", "combined"), ("tie/demo.mp4", "tie_recording")):
        if sha(folder / rel) != evidence[key]["sha256"]:
            raise ValueError(rel)
    found = set()
    for rel in ("index.html", "right/review.html", "left/review.html"):
        page = folder / rel
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        found.add(page)
        for url in parser.links:
            f = (page.parent / url).resolve()
            if not f.is_relative_to(folder) or not f.is_file():
                raise ValueError(f"Unresolved review link: {url}")
            found.add(f)
        if rel == "index.html":
            continue
        run = evidence["runs"][page.parent.name]
        if (
            len(parser.times) != 21
            or parser.times != sorted(parser.times)
            or parser.times[-1] >= float(run["movie"]["duration"])
            or len({v for v in parser.links if v.endswith("-stereo.png")})
            != run["exposures"]
            or sha(page.parent / "demo.mp4") != run["movie"]["sha256"]
            or sha(page.parent / "ownership.png") != run["sha256"]["ownership.png"]
        ):
            raise ValueError(f"Check failed for {rel}")
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(found)}


def build(src, external, dest):
    dest.mkdir(parents=True, exist_ok=False)

    def copy(name):
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / name, dest / name)

    for name in (
        "full.mp4",
        "tie/demo.mp4",
        "installation.png",
        "installation-rear.png",
        "right/review-1200.png",
        "tie/stereo-590.png",
    ):
        copy(name)
    html = (src / "index.html").read_text(encoding="utf-8")
    (dest / "index.html").write_text(
        html.replace("</nav>", "</nav>" + EXTRA, 1), encoding="utf-8", newline="\n"
    )
    for hand in ("right", "left"):
        copy(hand + "/demo.mp4")
        copy(hand + "/ownership.png")
        shutil.copyfile(external / (hand + ".mp4"), dest / hand / "external.mp4")
        page = src / hand / "review.html"
        if (
            sha(page)
            != json.loads(EVIDENCE.read_text(encoding="utf-8"))["runs"][hand]["sha256"][
                "review.html"
            ]
        ):
            raise ValueError("Unrecognized recording page")
        html = page.read_text(encoding="utf-8")
        for name in re.findall(r'value="\./([0-9]{5}-stereo\.png)"', html):
            copy(hand + "/" + name)
        html = html.replace("<main>", VIEWS + "<main>").replace(
            "</script>", SWITCH + "</script>"
        )
        (dest / hand / "review.html").write_text(html, encoding="utf-8", newline="\n")
    (dest / "manifest.json").write_text(
        json.dumps(check(dest), indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def verify(dest):
    actual = check(dest)
    if actual != json.loads((dest / "manifest.json").read_text(encoding="utf-8")):
        raise ValueError("Review digest mismatch")
    print("Offline review verified:", len(actual), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--build", nargs=2, type=Path, metavar=("RECORDINGS", "EXTERNAL")
    )
    args = parser.parse_args()
    if args.build:
        build(*args.build, args.dest)
    verify(args.dest)
