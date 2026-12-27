# AutoStitch-Sim · Windows / Ubuntu 离线双臂工作台

> **关联实机项目与研究主页**：分体式模块化腔镜手术机器人实机搭建与缝合展示见 [`modular-dual-arm-laparoscopic-surgical-robot`](https://github.com/Krist21a/modular-dual-arm-laparoscopic-surgical-robot)；更多机器人交互研究见 [krist21a.github.io](https://krist21a.github.io/?lang=zh)。

## 三针连续收紧实验

在工作副本运行 `python run.py s7-s8 --view close`，按 Enter 启动。三针结束后沿用同一根线，由两把 420006 分别夹住两端，尝试绕钳、对拉和松手。独立的 `s8` 仍提供原送线夹对照。[连续实验、载荷协议与失败记录](docs/CONTINUOUS.md) 中区分机械臂绕行、缝线成环和松手后的保持效果。

## 换电脑复核

**只看演示**　登录有权限的 GitHub 账号，[下载完整 ZIP](https://github.com/Krist21a/AutoStitch-Sim/archive/refs/heads/main.zip)，解压整个目录，用 Chrome 或 Edge 打开 `review/index.html`。无需安装 Python、MuJoCo 或 Git LFS。选择一个逐针检查页面，点击动作或逐帧查看。可在同一时刻切换原始双目与整机近景。页面含两组各三针的录像、29 组双目曝光及送线夹试验。Ubuntu 也可运行 `bash run.sh review`。

**运行仿真**　以下命令适用于 Ubuntu 桌面、可用的 OpenGL 驱动和已登录的 GitHub CLI。已解压 ZIP 时直接在仓库目录执行最后两行。安装脚本优先使用 [uv](https://docs.astral.sh/uv/) 获取 Python 3.11，也可使用本机带 venv 的 `python3.11`。首次安装依赖需要网络或本地缓存。

```bash
gh repo clone Krist21a/AutoStitch-Sim
cd AutoStitch-Sim
bash setup.sh
bash run.sh s7
```

按 **Enter** 启动，**空格** 暂停，**F1** 整机，**F5** 垫面近景，**9** 原始双目。桌面需有 GLFW 所用的 OpenGL 和 X11 库。S8 中文标注需要 `fontconfig` 和 `fonts-noto-cjk`。命令行播放 MP4 需 `ffmpeg`。详见[换机检查与重算](docs/INSTALLED.md#换机复核)。

**内部科研专用**　仓库含[精确派生场景及第三方许可](scene/README.md)。请保留私有访问限制。仿真不需要外接盘、真机、原始 CAD 或原始场景文件。

## 三维软垫

S7、S7-left、S8 的交互入口默认使用局部三维四面体软垫。Windows 下在仓库目录运行 `python run.py s7 --view close` 看穿刺，`python run.py s8` 看拉紧，按 Enter 启动、R 复位。加 `--pad original` 对照旧模型。三针与送线夹仍分开初始化。[形变、间隙、回张和复核命令](docs/FLEXPAD.md)

## 操作入口

**完整演示**　`./run.sh review` 打开本地复核页，含左右手版本、夹持对照图、过孔与外载曲线。`./run.sh full-demo` 先播放三针，再展示送线夹独立拉紧、绕线与松手的试验。前后两段沿用同一组过孔位置。详见[当前安装、接触模型和核验](docs/INSTALLED.md)。

**看连续三针**　`./run.sh demo` 播放本机录制的 4 倍速仿真复核视频。按空格暂停，用方向键跳转。运行 `xdg-open review/right/review.html` 分针复看或检查双目原图。

**操作仿真**　运行 `./run.sh s7`，窗口获得焦点后按 **Enter**。默认并排显示原始双目。在每只眼中，操作者右手控制的 UR5e 在画面右侧持针进针。左手控制的 UR5 从画面左侧接针引线，再把针交回右手。三次循环之间保持同一根针和同一条线。**F5** 操作者近景，**9** 双目，**F1** 整机，**R** 复位。先用默认速度。完成后按 **K** 可带入本次针尾经过的孔位，另行试验送线夹拉紧和绕线。反向持针用 `./run.sh s7-left`，仅看回放用 `./run.sh demo-left`。

**看整机**　按 F1 从缝合垫朝底座看，左边 UR5e，右边 UR5。旧安装的复现入口为 `./run.sh s7-original`，旧录像入口 `./run.sh demo-original` 需本机旧记录。[旧安装与准静态线模型记录](docs/S7.md)

**三针后的线材试验**　运行 `./run.sh s8` 后按 Enter。两端送线夹拉紧、绕线并松手。用 `./run.sh s8-demo` 看本机记录。[模型、外载试验及滑脱记录](docs/S8.md)。此阶段单独验证线材和垫面，尚未接入双臂换抓。

在此仓库打开终端，运行任意一条命令。无需挂载 F 盘。首次模型编译可能需要数十秒。

```bash
./run.sh s0
./run.sh s1
./run.sh s2
./run.sh s25
./run.sh s3
./run.sh s4
./run.sh s5
./run.sh s6
./run.sh s7
```

S1、S2、S25 默认采用[等高底座、肩盖朝外的空载布局](docs/INSTALLED.md#空载整机与取景)，可加 `--layout original` 复查此前的固定端口和复位姿态。Windows 用 `python run.py s1` 看整机，用 `python run.py s2 --view bench` 操作。S7 和 S7-left 共用这套固定端口，分别求解自由针的预装和交接。Windows 下在两个终端中分别运行 `python run.py s7 --view bench --window-side left` 和 `python run.py s7-left --view bench --window-side right` 可并排看整机。[持针布局和三针复核](docs/INSTALLED.md#等高布局下的持针与三针复核)。S3–S6 保留原始安装用于复现各自的接触实验。S0 为窗口与渲染检查。S1 先看整机和机械装配。S2 进入双腕视图，用固定端口约束控制 TCP。仅在仿真窗口获得焦点后操作，按住运动键，松开制动。首次请使用低速档。

## S3–S6 实验

**复看旧双膜实验**　运行 `./run.sh s6`，窗口获得焦点后按一次 **Enter**。默认并排显示两眼，左手 UR5 取针，右手 UR5e 接针，穿过两层合成膜后引线，末态自动暂停。请同时看底部的 `Done`、`holes 2/2` 和 `thread 2/2`。标称动作约 84 秒仿真时间，桌面实际耗时取决于计算负载。

| 命令 | 操作内容 |
|---|---|
| `./run.sh s3` | 观察自由针接触、抬升、双手交接、回架和释放 |
| `./run.sh s4` | 观察有意偏移后的双目修正和交接 |
| `./run.sh s5` | 观察仅用运动学与接触反馈时的膜变形、穿刺和缝线运动 |
| `./run.sh s6` | 加入进针前的双目反馈，执行单针实验 |

四个窗口都可以按住 **F** 分段运行，松开制动，或按 **Enter** 启停自动流程。空格暂停或恢复，恢复后重新按 Enter。失焦会清除运动请求。**R** 复位，**9** 双目，**F11** 和 **F12** 分眼，**F1** 整机。速度档 F9 是指令限幅，S3–S6 默认 2 档。手动操作沿用 S2 按键，主动改变夹持后请先复位再跑完整实验。

[实测结果和复现](docs/S3_S6_RESULTS.md) · [三篇论文、郭博皓代码及迁移差距](docs/PAPERS_AND_TRANSFER.md)。本机运行 `xdg-open runs/experiments/review.html` 可复核本次 S6 关键帧和曲线，原始日志和页面都只在本机保存。

## 内窥镜

左手 L 绑定 UR5，右手 R 绑定 UR5e。窗口、视觉输入、复核页和录像统一沿用原始传感器方向。左眼在左，右眼在右。图像不做水平镜像或额外旋转。F11、F12 分别选择左眼和右眼，数字 9 并列显示。F1 和 F5 为独立外部观察相机。手别按控制器和机械臂绑定。[G 盘安装侧与当前模型的区别](docs/G_DRIVE.md)

**S2.5 双臂准备**　运行 `./run.sh s25`。按住 F 至下方出现 At pose，默认约 18 秒，按一次 F9 后约 10 秒。F 会同时控制两臂。松开制动，按住可继续。检查上方两臂均显示 2/2。空格暂停或恢复。[准备动作和遮挡核验](docs/S25_RESULTS.md)

运行 `./run.sh s1 --view scope` 看装配，`./run.sh s2 --view stereo` 看双目。复位时右臂工具点在右眼画幅外。在刚启动的 S2 中按 2 选右臂，按住 A 约 4 秒再松开，可观察两眼中的工具点。[场景来源、原图和核验步骤](docs/SCOPE.md)

## 共用按键

| 操作 | 按键 |
|---|---|
| 操作者左 UR5、右 UR5e | 1、2 |
| 整机、正视、侧视、俯视、操作近景 | F1 至 F5 |
| 坐标系和端口、单腕、状态条、速度档 | F6、F7、F8、F9 |
| 对准所选臂的器械机匣和滑台 | F10 |
| 镜架侧视、双目并排 | 数字 0、9 |
| 左眼、右眼 | F11、F12 |
| 外壳实体、半透明、拆壳循环 | H |
| 碰撞代理 | C |
| 旋转、平移、缩放外部观察相机 | 鼠标左拖、右拖、滚轮 |
| 暂停、恢复 | 空格 |
| 回到已检查的初始姿态 | R |
| 退出 | Esc |

## S1 装配核对

Tab 依次选择六个 UR 关节、进给、滚转、俯仰、偏航、开度和四个独立检查盘。方向键 ← / → 正反微动。G 张开，B 闭合。进给以米计，其余以弧度计。盘角没有实测标定，检查模式只改变盘的可见方向。按 H 查看内部滑台和电机。按 1 或 2 再按 F10 核对机匣，F1 返回全景。场景进给上限为 200 mm，安装后还要满足机匣与导向座等几何间距，导向座单项检查在约 161.7 mm 拦停。从默认姿态单独进给时工作台会更早拦停，左臂约 135.6 mm，右臂约 156.4 mm。反向微动退出。此模式允许单轴运动离开 RCM，不能拿来评价闭环跟踪。

## S2 操作

在 S2 和 S2.5 中均可按住 F 执行双臂入镜准备动作。其他运动键需先松开。

| 运动 | 单臂或双臂模式中的左臂 | 双臂模式中的右臂 |
|---|---|---|
| X− / X+ | A / D | J / L |
| Y− / Y+ | S / W | K / I |
| Z− / Z+ | Q / E | U / O |
| 绕所选轴转动，保持 TCP 位置 | 按住 Shift 和上面对应的键 | 同左 |
| 沿杆方向前进 / 后退 | T / Y | N / M |
| 张开 / 闭合 | G / B | P / 分号 |

按 1 或 2 选择单臂时，均用第一列。3 进入双臂模式。V 切换世界轴和工具轴。先用 F1 看全局，F5 回近景。尝试 D 移动、Shift+D 定点转腕、G 开合，然后切换到另一臂。按 3 同时按住 D 和 J 让钳尖靠近，遇到距离提示时松开，A 与 L 反向退出。验证切换窗口后松键、返回时重新按键才会继续。异常时停止输入，检查原因，R 可复位。请记录实际手感、是否看清双叶和制动情况。

## 复核

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m pytest -q tests
python -m evaluation.run --suite s2 --seed 260909 --workers 16 --out runs/s2
python -m evaluation.edges
python -m evaluation.directions
python -m evaluation.continuous
```

各评估入口打印独立结果目录。主评估目录可用 python -m evaluation.summary 传入目录名汇总。./run.sh s2 --benchmark 会运行有明确标记的自动输入性能检查，期间请勿手动操作。普通窗口的状态记录只保存在本机 runs 中。

## 参数边界

仿真使用 two7 当前场景、独立官方 UR 模型、带壳装配和暂选 420006 双侧器械。视觉外壳、导轨与腕部为网格，碰撞使用单独的几何代理。台面、立柱、固定镜架和双目来自当前仿真场景。S0–S4 保留场景静态背景，S5 和 S6 使用新增的双层合成膜试件。S7 改用场景中的切口垫和自由针，换位版使用有质量、半径、摩擦和接触的离散线段，针道按仿真记录的实际过孔约束。器械接口、关节加速度和安全间距均为仿真假设。机械臂采用运动学积分。自由针、薄膜和线分别求解，质量、摩擦和传动未经实物辨识。硬件序号和安装位未确认。旧手眼、盘角、DH、TCP 和回差禁用。场景第十轴输出与工具 TCP 分开验证。

本地只读包与非隔离展开目录由 AUTOSTITCH_BUNDLE 和 AUTOSTITCH_RAW 配置。默认读取 ~/research 下的副本。新电脑无原包时自动使用仓库内的派生场景，可用 `AUTOSTITCH_PORTABLE=1` 强制使用。禁止上传原始资产、日志或连接机器人。项目不含硬件驱动。零件与控制检查详见 docs 中各阶段的结果说明。
