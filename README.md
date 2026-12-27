<div align="center">

# AutoStitch-Sim

**双臂 UR5 / UR5e 腔镜手术缝合离线仿真与验证工作台（MuJoCo · Windows / Ubuntu）**

[![MuJoCo](https://img.shields.io/badge/MuJoCo-Offline_Sim-0F172A?style=flat-square)](https://mujoco.org/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://docs.astral.sh/uv/)
[![Robot](https://img.shields.io/badge/Arms-UR5%20%2B%20UR5e-1E3A8A?style=flat-square)](docs/INSTALLED.md)
[![OS](https://img.shields.io/badge/OS-Windows%20%7C%20Ubuntu-334155?style=flat-square)](docs/INSTALLED.md)
[![No Hardware Drivers](https://img.shields.io/badge/Mode-Simulation_Only-64748B?style=flat-square)](scene/README.md)

**中文** · [English](README.en.md) · [零安装演示页](review/index.html) · [快速开始](#-快速开始) · [阶段总表](#-s0s8-阶段总表) · [操作按键](#-交互按键与手动控制) · [研究主页](https://krist21a.github.io/?lang=zh)

</div>

> **关联实机项目与研究主页**：分体式模块化腔镜手术机器人实机搭建与缝合展示见 [`modular-dual-arm-laparoscopic-surgical-robot`](https://github.com/Krist21a/modular-dual-arm-laparoscopic-surgical-robot)；更多可复现机器人交互研究见 [krist21a.github.io](https://krist21a.github.io/?lang=zh)。

<div align="center">
  <img src="review/installation.png" alt="AutoStitch-Sim 双臂 UR5/UR5e 离线仿真工作台全景" width="92%" />
  <br /><sub>双臂 UR5（左 L）+ UR5e（右 R）带壳装配与固定内窥镜离线仿真工作台全景</sub>
</div>

---

## ✨ 视觉预览

<table>
  <tr>
    <td align="center" width="50%">
      <img src="review/left/09437-stereo.png" alt="双目内窥镜原始视图" width="100%" />
      <sub><b>原始双目内窥镜视口</b>（左眼在左 / 右眼在右，不做水平镜像）</sub>
    </td>
    <td align="center" width="50%">
      <img src="review/left/ownership.png" alt="双臂持针交接与归属验证" width="100%" />
      <sub><b>持针交接与归属核验</b>（离散缝线、过孔约束与夹持状态跟踪）</sub>
    </td>
  </tr>
</table>

---

## 🧭 系统架构

```mermaid
flowchart LR
    A["场景与模型层<br/>two7 派生场景 · UR5/UR5e · 420006 器械"] --> B["物理与接触层<br/>MuJoCo · 三维四面体软垫 · 离散缝线"]
    B --> C["视觉与传感层<br/>原始双目内窥镜 · 外部观察相机"]
    C --> D["规划与安全层<br/>RCM 约束 · 碰撞代理 · 阶段状态机"]
    D --> E["验证与复核层<br/>pytest · evaluation.* · 离线 HTML 复核页"]
```

- **离线可移植**：不依赖外接盘、真机、原始 CAD 或原始场景包；无本地原包时自动切换仓库内置派生场景（或设置 `AUTOSTITCH_PORTABLE=1`）。
- **左右手严格绑定**：左手 `L` 绑定 **UR5**，右手 `R` 绑定 **UR5e**，窗口、视觉输入与复核录像统一保持原始传感器方向。
- **三维软垫默认启用**：`s7`、`s7-left`、`s8` 默认使用局部三维四面体软垫，可加 `--pad original` 对照旧模型（详见 [`docs/FLEXPAD.md`](docs/FLEXPAD.md)）。

---

## 🚀 快速开始

### 1. 零安装直接看演示

1. 下载或克隆本仓库，用 Chrome / Edge 直接打开 [`review/index.html`](review/index.html)（无需 Python、MuJoCo 或 Git LFS）。
2. 可切换逐针检查页面、原始双目与整机近景（含左右手三针录像、29 组双目曝光及送线夹试验）。Ubuntu 下也可运行 `bash run.sh review`。

### 2. 运行交互仿真

以下命令适用于 Ubuntu 桌面（需 OpenGL / X11；S8 中文标注需 `fontconfig` 与 `fonts-noto-cjk`；MP4 播放需 `ffmpeg`）。安装脚本优先使用 [uv](https://docs.astral.sh/uv/) 获取 Python 3.11。

```bash
gh repo clone Krist21a/AutoStitch-Sim
cd AutoStitch-Sim
bash setup.sh
bash run.sh s7
```

**常用实验入口（Windows / Ubuntu）**：

```bash
# 三针连续 + 同一根线收紧对照实验（Windows）
python run.py s7-s8 --view close

# 三维软垫穿刺 / 拉紧对照
python run.py s7 --view close        # 加 --pad original 对照旧模型
python run.py s8

# 等高布局与双臂并排查看（Windows 两个终端）
python run.py s7 --view bench --window-side left
python run.py s7-left --view bench --window-side right

# Ubuntu 复核与视频演示
./run.sh review                      # 打开本地复核页
./run.sh full-demo                   # 三针 + 送线夹连续回放
./run.sh demo                        # 4 倍速三针仿真视频
./run.sh demo-left                   # 反向持针回放
./run.sh s8-demo                     # S8 线材试验回放
```

启动仿真后按 **`Enter`** 开始、**`空格`** 暂停、**`F1`** 整机视角、**`F5`** 垫面近景、**`9`** 原始双目、**`R`** 复位。

---

## 📋 S0–S8 阶段总表

| 阶段 / 入口 | 内容与验证重点 | 文档 |
| :--- | :--- | :--- |
| `s0` | 窗口与渲染基础检查 | [`docs/S0_RESULTS.md`](docs/S0_RESULTS.md) |
| `s1` | 整机装配、机匣滑台与限位核对（默认等高底座；`--layout original` 对照旧布局） | [`docs/S1_RESULTS.md`](docs/S1_RESULTS.md) · [`docs/INSTALLED.md`](docs/INSTALLED.md) |
| `s2` | 固定端口（RCM）约束下双腕手动 TCP 操作 | [`docs/S2_RESULTS.md`](docs/S2_RESULTS.md) |
| `s25` | 双臂入镜准备动作与视野遮挡核验 | [`docs/S25_RESULTS.md`](docs/S25_RESULTS.md) |
| `s3` | 自由针接触、抬升、双手交接、回架与释放 | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s4` | 有意偏移后的双目视觉修正与交接 | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s5` | 仅运动学与接触反馈下的双层合成膜变形、穿刺与引线 | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s6` | 加入进针前双目反馈的单针穿刺与引线实验 | [`docs/S3_S6_RESULTS.md`](docs/S3_S6_RESULTS.md) |
| `s7` / `s7-left` | 连续三针（共用同一根针与同一条离散缝线，支持三维软垫与过孔约束） | [`docs/S7.md`](docs/S7.md) · [`docs/FLEXPAD.md`](docs/FLEXPAD.md) |
| `s8` | 三针后送线夹拉紧、绕线与松手试验（含外载与滑脱记录） | [`docs/S8.md`](docs/S8.md) |
| `s7-s8` | 连续实验：三针结束后沿用同一根线由两把 420006 对拉与松手 | [`docs/CONTINUOUS.md`](docs/CONTINUOUS.md) |

**延伸参考文档**：[`docs/SCOPE.md`](docs/SCOPE.md)（内窥镜来源与核验） · [`docs/VALIDATION.md`](docs/VALIDATION.md)（验证口径） · [`docs/PAPERS_AND_TRANSFER.md`](docs/PAPERS_AND_TRANSFER.md)（论文与迁移差距） · [`docs/G_DRIVE.md`](docs/G_DRIVE.md)（安装侧差异）。

---

## 🧪 自动化复核命令

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m pytest -q tests
python -m evaluation.run --suite s2 --seed 260909 --workers 16 --out runs/s2
python -m evaluation.edges
python -m evaluation.directions
python -m evaluation.continuous
```

各评估入口会打印独立结果目录；可用 `python -m evaluation.summary <dir>` 汇总主评估结果。`./run.sh s2 --benchmark` 会运行自动输入性能检查（期间请勿手动操作）。运行 `xdg-open review/right/review.html` 可分针检查双目原图。

---

## 🎮 交互按键与手动控制

<details>
<summary><b>展开查看完整快捷键与 S1 / S2 操作说明</b></summary>

### 共用按键

| 操作 | 按键 |
| :--- | :--- |
| 操作者左 UR5、右 UR5e | `1`、`2` |
| 整机、正视、侧视、俯视、操作近景 | `F1` 至 `F5` |
| 坐标系和端口、单腕、状态条、速度档 | `F6`、`F7`、`F8`、`F9` |
| 对准所选臂的器械机匣和滑台 | `F10` |
| 镜架侧视、双目并排 | `0`、`9` |
| 左眼、右眼 | `F11`、`F12` |
| 外壳实体、半透明、拆壳循环 | `H` |
| 碰撞代理 | `C` |
| 旋转、平移、缩放外部观察相机 | 鼠标左拖、右拖、滚轮 |
| 暂停、恢复 / 复位 / 退出 | `空格` / `R` / `Esc` |

### S1 装配核对

- `Tab` 依次选择 6 个 UR 关节、进给、滚转、俯仰、偏航、开度和 4 个独立检查盘；`←` / `→` 正反微动；`G` 张开，`B` 闭合。
- 场景进给上限为 **`200 mm`**，导向座单项检查在约 **`161.7 mm`** 拦停；从默认姿态单独进给时工作台会更早拦停（左臂约 **`135.6 mm`**，右臂约 **`156.4 mm`**），反向微动退出。
- 此模式允许单轴运动离开 RCM，**不能**用来评价闭环跟踪。

### S2 双臂操作

在 `s2` 和 `s25` 中均可按住 **`F`** 执行双臂入镜准备动作（其他运动键需先松开）。`1` / `2` 选单臂时均用第一列，`3` 进入双臂模式，`V` 切换世界轴与工具轴。

| 运动 | 单臂或双臂模式中的左臂 | 双臂模式中的右臂 |
| :--- | :--- | :--- |
| X− / X+ | `A` / `D` | `J` / `L` |
| Y− / Y+ | `S` / `W` | `K` / `I` |
| Z− / Z+ | `Q` / `E` | `U` / `O` |
| 绕所选轴转动（保持 TCP 位置） | 按住 `Shift` + 对应方向键 | 同左 |
| 沿杆方向前进 / 后退 | `T` / `Y` | `N` / `M` |
| 张开 / 闭合 | `G` / `B` | `P` / `;` |

</details>

---

## ⚠️ 参数边界与许可说明

- 仿真使用 `two7` 当前场景、独立官方 UR 模型、带壳装配与暂选 `420006` 双侧器械；视觉外壳、导轨与腕部为网格，碰撞使用独立几何代理。
- **机械臂采用运动学积分**；自由针、薄膜和离散缝线分别求解，质量、摩擦和传动未经实物辨识；器械接口、关节加速度和安全间距均为仿真假设。
- 硬件序号和安装位未确认；旧手眼、盘角、DH、TCP 和回差禁用；场景第十轴输出与工具 TCP 分开验证。
- 环境变量 `AUTOSTITCH_BUNDLE` / `AUTOSTITCH_RAW` 可指向本地只读包（默认 `~/research`）；无原包时自动使用仓库内派生场景，也可用 `AUTOSTITCH_PORTABLE=1` 强制启用。
- **不含硬件驱动，禁止连接真实机器人或上传原始资产/日志。** 派生场景与第三方许可详见 [`scene/README.md`](scene/README.md)。
