<div align="center">

# AutoStitch-Sim

**Offline Dual-Arm UR5 / UR5e Laparoscopic Suturing Simulator & Validation Workbench (MuJoCo · Windows / Ubuntu)**

[![MuJoCo](https://img.shields.io/badge/MuJoCo-Offline_Sim-0F172A?style=flat-square)](https://mujoco.org/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://docs.astral.sh/uv/)
[![Robot](https://img.shields.io/badge/Arms-UR5%20%2B%20UR5e-1E3A8A?style=flat-square)](docs/INSTALLED.md)
[![OS](https://img.shields.io/badge/OS-Windows%20%7C%20Ubuntu-334155?style=flat-square)](docs/INSTALLED.md)
[![No Hardware Drivers](https://img.shields.io/badge/Mode-Simulation_Only-64748B?style=flat-square)](scene/README.md)

[中文](README.md) · **English** · [Offline Review Page](review/index.html) · [Quick Start](#-quick-start) · [S0–S8 Stages](#-s0s8-stage-overview) · [Controls](#-keybindings--manual-controls) · [Research Site](https://krist21a.github.io/)

</div>

> **Companion Hardware Showcase & Research Site**: See [`modular-dual-arm-laparoscopic-surgical-robot`](https://github.com/Krist21a/modular-dual-arm-laparoscopic-surgical-robot) for the real dual-arm surgical robot hardware build and live suturing showcase, and [krist21a.github.io](https://krist21a.github.io/) for companion interactive studies.

<div align="center">
  <img src="review/installation.png" alt="AutoStitch-Sim dual-arm UR5/UR5e offline workbench overview" width="92%" />
  <br /><sub>Dual-arm UR5 (left, L) + UR5e (right, R) enclosed assembly and fixed stereo endoscope offline workbench</sub>
</div>

---

## ✨ Visual Preview

<table>
  <tr>
    <td align="center" width="50%">
      <img src="review/left/09437-stereo.png" alt="Raw stereo endoscope view" width="100%" />
      <sub><b>Raw Stereo Endoscope Viewport</b> (left eye left, right eye right — no horizontal mirroring)</sub>
    </td>
    <td align="center" width="50%">
      <img src="review/left/ownership.png" alt="Bimanual handover ownership verification" width="100%" />
      <sub><b>Handover &amp; Ownership Audit</b> (discrete thread segments, hole constraints &amp; grasp tracking)</sub>
    </td>
  </tr>
</table>

---

## 🧭 System Architecture

```mermaid
flowchart LR
    A["Scene &amp; Models<br/>two7 derived scene · UR5/UR5e · 420006 tools"] --> B["Physics &amp; Contact<br/>MuJoCo · 3D tetrahedral pad · discrete thread"]
    B --> C["Stereo Sensing<br/>Raw stereo endoscope · external cameras"]
    C --> D["Planning &amp; Guards<br/>RCM constraints · collision proxies · stages"]
    D --> E["Verification &amp; Review<br/>pytest · evaluation.* · offline HTML review"]
```

- **Portable & Offline**: Runs without external drives, real hardware, original CAD, or raw scene bundles (falls back to the bundled derived scene automatically, or force via `AUTOSTITCH_PORTABLE=1`).
- **Strict Handedness**: Left `L` binds to **UR5** and right `R` binds to **UR5e** consistently across viewports, vision inputs, and review videos.
- **3D Deformable Pad by Default**: Interactive `s7`, `s7-left`, and `s8` entries default to a local 3D tetrahedral pad; pass `--pad original` to compare with the previous model ([`docs/FLEXPAD.md`](docs/FLEXPAD.md)).

---

## 🚀 Quick Start

### 1. Zero-Install Visual Review

1. Download or clone this repository and open [`review/index.html`](review/index.html) directly in Chrome or Edge — no Python, MuJoCo, or Git LFS required.
2. Inspect per-stitch views, raw stereo exposures, and suture-clip tension trials (on Ubuntu, you can also run `bash run.sh review`).

### 2. Run Interactive Simulation

The Ubuntu setup script prefers [uv](https://docs.astral.sh/uv/) for Python 3.11 (OpenGL / X11 required; `fontconfig` and `fonts-noto-cjk` for S8 Chinese labels; `ffmpeg` for CLI video playback).

```bash
gh repo clone Krist21a/AutoStitch-Sim
cd AutoStitch-Sim
bash setup.sh
bash run.sh s7
```

**Common experiment commands (Windows / Ubuntu)**:

```bash
# Continuous 3-stitch + tensioning protocol on the same thread (Windows)
python run.py s7-s8 --view close

# 3D tetrahedral pad puncture / tension checks
python run.py s7 --view close        # add --pad original to compare previous model
python run.py s8

# Side-by-side left/right handedness bench inspection (two Windows terminals)
python run.py s7 --view bench --window-side left
python run.py s7-left --view bench --window-side right

# Ubuntu review & video replay helpers
./run.sh review                      # open local HTML review hub
./run.sh full-demo                   # 3-stitch + clip tensioning replay
./run.sh demo                        # 4x-speed 3-stitch video
./run.sh demo-left                   # reversed handedness replay
./run.sh s8-demo                     # S8 thread trial replay
```

Press **`Enter`** to start, **`Space`** to pause, **`F1`** for overview, **`F5`** for pad close-up, **`9`** for stereo side-by-side, and **`R`** to reset.

---

## 📋 S0–S8 Stage Overview

| Stage / Entry | Scope | Docs (Chinese notes) |
| :--- | :--- | :--- |
| `s0` | Window and rendering sanity check | [`docs/S0_RESULTS.md`](docs/S0_RESULTS.md) |
| `s1` | Full assembly, carriage & limit check (equal-height bench default; `--layout original` for legacy pose) | [`docs/S1_RESULTS.md`](docs/S1_RESULTS.md) · [`docs/INSTALLED.md`](docs/INSTALLED.md) |
| `s2` | Manual bimanual TCP teleoperation under software RCM port constraints | [`docs/S2_RESULTS.md`](docs/S2_RESULTS.md) |
| `s25` | Bimanual entry-into-view preparation & occlusion verification | [`docs/S25_RESULTS.md`](docs/S25_RESULTS.md) |
| `s3` | Free-needle contact, lift, handover, rack return & release | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s4` | Stereo correction & handover after intentional offset injection | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s5` | Dual-layer synthetic membrane deformation, puncture & pull-through (kinematics + contact only) | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s6` | Single-stitch experiment with pre-entry stereo visual feedback | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s7` / `s7-left` | Continuous 3-stitch cycle sharing one needle and one discrete thread (3D pad + hole constraints) | [`docs/S7.md`](docs/S7.md) · [`docs/FLEXPAD.md`](docs/FLEXPAD.md) |
| `s8` | Post-stitch thread tensioning, wrap & release with suture clips (load & slip logs) | [`docs/S8.md`](docs/S8.md) |
| `s7-s8` | Continuous run carrying the exact thread into dual `420006` pulling & release | [`docs/CONTINUOUS.md`](docs/CONTINUOUS.md) |

**Additional docs**: [`docs/SCOPE.md`](docs/SCOPE.md) · [`docs/VALIDATION.md`](docs/VALIDATION.md) · [`docs/PAPERS_AND_TRANSFER.md`](docs/PAPERS_AND_TRANSFER.md) · [`docs/G_DRIVE.md`](docs/G_DRIVE.md).

---

## 🧪 Automated Verification Commands

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m pytest -q tests
python -m evaluation.run --suite s2 --seed 260909 --workers 16 --out runs/s2
python -m evaluation.edges
python -m evaluation.directions
python -m evaluation.continuous
```

Summarize any main evaluation directory with `python -m evaluation.summary <dir>`. Run `./run.sh s2 --benchmark` for automated performance checks (avoid manual input during benchmarking), and `xdg-open review/right/review.html` to inspect per-stitch stereo frames.

---

## 🎮 Keybindings & Manual Controls

<details>
<summary><b>Expand shared shortcuts and S1 / S2 manual controls</b></summary>

### Shared Shortcuts

| Action | Key |
| :--- | :--- |
| Select left UR5 / right UR5e | `1`, `2` |
| Overview, front, side, top, task close-up | `F1` – `F5` |
| Frames & ports, single wrist, status bar, speed gear | `F6`, `F7`, `F8`, `F9` |
| Focus instrument housing & rail of selected arm | `F10` |
| Scope side view / side-by-side stereo | `0`, `9` |
| Left eye / right eye | `F11`, `F12` |
| Cycle shell solid / translucent / hidden | `H` |
| Toggle collision proxies | `C` |
| Orbit / pan / zoom external camera | Left drag / right drag / scroll |
| Pause / reset / quit | `Space` / `R` / `Esc` |

### S1 Assembly Check

- `Tab` cycles 6 UR joints, insertion, roll, pitch, yaw, jaw opening, and 4 inspection disks; `←` / `→` jog; `G` open, `B` close.
- Insertion limit is **`200 mm`** (guide-seat check stops near **`161.7 mm`**; from default pose the bench stops earlier at **`~135.6 mm`** left / **`~156.4 mm`** right).
- Single-axis jogging in S1 is allowed to leave RCM and must **not** be used to score closed-loop tracking.

### S2 Bimanual Teleoperation

Hold **`F`** in `s2` / `s25` for bimanual entry preparation (release other motion keys first). `1` / `2` single-arm modes both use the first column; `3` enables dual-arm mode; `V` toggles world vs. tool axes.

| Motion | Left arm (or active single arm) | Right arm (dual-arm mode) |
| :--- | :--- | :--- |
| X− / X+ | `A` / `D` | `J` / `L` |
| Y− / Y+ | `S` / `W` | `K` / `I` |
| Z− / Z+ | `Q` / `E` | `U` / `O` |
| Rotate around axis (TCP fixed) | `Shift` + corresponding key | Same |
| Advance / retract along shaft | `T` / `Y` | `N` / `M` |
| Open / close jaw | `G` / `B` | `P` / `;` |

</details>

---

## ⚠️ Modeling Boundaries & Notices

- Uses the derived `two7` scene, standalone official UR models, enclosed assemblies, and provisional `420006` instruments; visual meshes and collision proxies are maintained separately.
- **Arms are kinematically integrated**; needle, membranes, and discrete thread segments are solved separately with uncalibrated mass, friction, and transmission. Interfaces, accelerations, and clearance margins are simulation assumptions.
- Hardware serial numbers and mounting slots are unconfirmed; legacy hand-eye, disk-angle, DH, TCP, and backlash parameters are disabled.
- Optional environment variables `AUTOSTITCH_BUNDLE` / `AUTOSTITCH_RAW` point to local read-only bundles (default `~/research`); use `AUTOSTITCH_PORTABLE=1` to force the bundled derived scene.
- **No hardware drivers are included. Do not connect real robots or upload raw proprietary assets/logs.** See [`scene/README.md`](scene/README.md) for derived-scene details and third-party notices.
