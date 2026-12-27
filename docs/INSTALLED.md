# 当前安装、双目三针与缝线接触

Windows 使用 `python run.py`，Ubuntu 使用 `bash run.sh`。仿真不连接实物。所有材料、线材、端口、工具代理和摩擦参数均未经实物辨识。

| 入口 | 用途 |
|---|---|
| `./run.sh review` | 打开本地离线复核页，查看两臂录像、夹持核对图和带外载的失败曲线 |
| `./run.sh full-demo` | 看三针、试验切换说明、拉紧和绕线。前段按仿真时钟 4 倍速，后段原速 |
| `./run.sh demo` | 看 UR5e 从内镜右侧穿针的三针记录 |
| `./run.sh demo-left` | 看 UR5 从内镜左侧穿针的对照记录 |
| `./run.sh s1` | 从缝合垫一侧看整机，F1 返回整机。原持针安装标注图在 [review/installation.png](../review/installation.png) |
| `./run.sh s2`、`./run.sh s25` | 双臂固定 RCM 调试，近景或原始双目 |
| `./run.sh s7`、`./run.sh s7-left` | 右手穿针、左手穿针。Enter 启动或停止自动动作，可加 `--auto` 在窗口获焦后运行 |
| `./run.sh s8` | 从本机的右手三针记录单独做线端试验。按 Enter 开始，T 切换外载后复位，N 单步 |
| `./run.sh s7-original`、`./run.sh demo-original` | 原场景安装及准静态线模型复核 |

S7 按住 F 推进，松开制动。空格暂停，R 重新预装针，Esc 退出。F5 看垫面，9 看双目，F11、F12 分别看左眼和右眼，F8 隐藏文字。S7 到达 Done 后按 K，程序按本次 12 个针尾过孔位置打开 S8，按 Enter 运行。失焦停止自动动作。S8 默认的独立入口没有本地记录时明确显示标称几何。S3 至 S6 仍使用各自原场景试件和原安装。

S7、S7-left、S8 的交互入口目前默认使用[三维软垫](FLEXPAD.md)。随仓库附带的录像和下方历史表格使用原模型。

## 空载整机与取景

S1、S2、S25 默认使用 [upright 空载配置](../configs/upright.yaml)。从垫面向底座看，左侧为 UR5e，右侧为 UR5。两侧安装盘等高，肩盖朝外，大臂上抬，肘部在各自导轨后方。F1 查看整机，F5 查看钳口，9 查看双目。S2 和 S25 中按住 F 取景，松开制动。R 重新求解复位姿态，Esc 退出。

空载配置使用原来的底座、机械链、器械、垫面和双目。安装盘高度为 514.65 mm。两处固定端口的世界坐标分别为 UR5 的 (+145, −425, 800) mm 和 UR5e 的 (−145, −425, 800) mm。端口位置是根据参考图提出的仿真假设，未经实物标定。端口在模型加载时设置，运动和复位过程中保持固定。每臂以独立肩角和插入量选择抬肘姿态，用该臂的运动学链联立求解钳尖位置与固定端口约束。取景目标只使用标称双目外参和关节反馈。

Windows 在仓库根目录逐条执行，先关闭当前窗口再运行下一条。Ubuntu 可将 `python run.py` 换为 `bash run.sh`。

```powershell
python run.py s1
python run.py s2 --view bench
python run.py s25
python run.py s1 --layout original
```

S1、S2 和 S25 加 `--layout original` 可复查此前的固定端口和空载姿态。历史录像与后文 991 周期的取景记录仍对应原试验。

在便携环境中用 `python -m evaluation.posture runs/posture-check` 将两种布局用同一镜位渲染到新目录，同时记录基座、肩轴、肘部、端口、钳尖、可见性和代理间隙。重复运行时请换一个未使用的目录。

## 等高布局下的持针与三针复核

`s7` 和 `s7-left` 默认使用与 S1 相同的等高安装和固定端口。复位时分别求解进针、接针两臂的钳口位姿和端口约束，检查关节范围、整机间隙以及进针臂两片钳叶对自由针的载荷。交接和交回仍由接触载荷判定。针弧从针尖起分为 24 段，进针与接针的抓持位置分别为 22.5 和 2.5，径向倾斜系数为 0.48 和 0.36。参数见 [upright.yaml](../configs/upright.yaml)。倾斜系数是相对负 Y 方向的比例。

在仓库根目录的两个 PowerShell 窗口分别执行以下两行。两个窗口停在预装状态。单独运行可省去 `--window-side`，省去 `--view bench` 时默认显示原始双目。点击要操作的窗口，按 Enter 启停，F1 看整机，F5 看垫面，9 看双目，R 复位。失焦会停止自动动作。

```powershell
python run.py s7 --view bench --window-side left
python run.py s7-left --view bench --window-side right
```

从已配置好依赖的仓库根目录重算两个方向。每次使用新的输出目录。仿真结束后独立复核过孔、夹持、缝线接触、手别、机械子步及钳垫间隙。`ownership.png` 将第一针的整机图、双目和钳叶载荷按时间对齐。

```powershell
$env:AUTOSTITCH_PORTABLE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_CACHE_DIR = "$PWD\.cache\numba"
$out = "runs/upright-$(Get-Date -Format yyyyMMdd-HHmmss)"
$py = '.\.venv\Scripts\python.exe'
foreach ($hand in @('right', 'left')) {
    $flags = @('--installed', '--layout', 'upright', '--pad', 'flex')
    if ($hand -eq 'left') { $flags += '--left-drive' }
    & $py -m evaluation.suture_optics --out "$out/optics-$hand" @flags
    if ($LASTEXITCODE) { throw "Optical check failed for $hand" }
    & $py -m evaluation.suture --out "$out/$hand" @flags
    if ($LASTEXITCODE) { throw "Suture stopped for $hand" }
    foreach ($check in @('suture_audit', 'thread_audit', 'handedness', 'suture_motion', 'pad_clearance', 'flex_audit', 'ownership')) {
        & $py -m "evaluation.$check" "$out/$hand"
        if ($LASTEXITCODE) { throw "$check failed for $hand" }
    }
}
```

历史安装可用 `python run.py s7 --layout original --pad original` 或 `python run.py s7-left --layout original --pad original` 复现。直接运行 `evaluation.suture --installed` 且省去 `--layout` 时仍复现历史安装。`s7-original` 单独保留更早的原场景和准静态线模型。仓库随附的录像和离线复核页仍展示历史记录。

## 等高持针布局的 Windows 复核

本节是阶段 1 的固定垫面记录，使用 `--pad original`。阶段 2 的试验单列在[三维软垫复核](FLEXPAD.md)。

便携场景，MuJoCo 3.17.0，默认速度档 2。下表为修改抓持位置后每个方向的一次完整离线实跑。每针都经历进针、双钳接针、拔针和双钳交回。两臂各自的 RCM 在世界坐标中保持固定。运动学复核依据记录的速度指令重建每个 2 ms 子步，逐周期对照记录的关节位置。

| 指标 | S7 · UR5e 进针 | S7-left · UR5 进针 |
|---|---:|---:|
| 完成针数 / 交回次数 | 3 / 3 | 3 / 3 |
| 仿真时间 | 276.50 s | 276.68 s |
| 针尖 / 针尾过面次数 | 12 / 12 | 12 / 12 |
| 双目曝光次数 | 15 | 16 |
| 双臂同时失夹周期数 | 0 | 0 |
| 双钳同时夹持的最短时长 | 0.82 s | 0.79 s |
| 针尖相对规划交点最大偏差 | 0.128 mm | 0.073 mm |
| 针尾相对针尖过孔最大偏差 | 0.323 mm | 0.168 mm |
| 运动复核子步数 | 138,250 | 138,340 |
| 子步最大 RCM 偏差 | 0.000319 mm | 0.000526 mm |
| 子步机械代理最小间隙 | 6.004 mm | 5.993 mm |
| 远端网格顶点至垫面最小垂直间隙 | 0.767 mm | 2.198 mm |
| 外露线子步最小间隙 | 0.02413 mm | 0.02467 mm |
| 外露线负间隙周期数 | 0 | 0 |
| 线材峰值应变 | 11.84% | 13.03% |

初次沿用旧抓持位置时，两个方向都在 0.10 s 因双目共同可见的标记少于三个而停机。重新选择抓持位置和接针方向后通过，未降低三标记识别门槛。另在相同关节位置下将双目图像水平平移 ±3 px，两个方向的校正量均随图像变化。遮挡右眼时均触发停机。

两组的关节范围、速度、加速度和制动检查均通过，峰值加速度触及允许上限，终速度为零。机械代理间隙的门槛为 1 mm，垫面顶点间隙和外露线接触另行检查。结果仅覆盖这两次确定性工况，端口是基于参考视图的仿真假设，未做实物标定或全网格连续碰撞检测。

## 位置和手别

| 操作者 | 型号及固定对象 | 从垫面向底座看 | 原始左眼和右眼 | 默认任务 |
|---|---|---|---|---|
| 左手 | UR5，L_ur5_base | 右，X 为 +300 mm | 画面左侧 | 接针、引线、交回 |
| 右手 | UR5e，R_ur5e_base | 左，X 为 −300 mm | 画面右侧 | 持针进针、接回 |

两种安装沿用相同的底座 X 坐标和手别。历史安装保留原端口，等高布局采用上文的固定端口假设。实物编号、基座位姿、镜体方向、接口偏差仍需核对。两臂各 11 个控制量，独立的机械参数和带壳工具链，手别始终按型号绑定。镜头位姿、左右眼顺序和像素方向保持原场景定义。每种穿针方向均单独求抓持姿态、逆解和 22 维控制指令。换位不修改基准 JSON，未引入历史标定。

## 仿真覆盖范围

- S7 采用双目彩色标记在停稳时校正，沿针弧驱动。自由针与四个运动钳叶在 MuJoCo 中接触。两臂按受约束运动学积分，固定端口，交接时先双侧夹持再释放。针尖穿垫阻力和针道采用简化模型。每针跨过两侧切口共四个边界，针尖与针尾各有四次过面。
- 外露线径 0.31 mm，名义节长 0.85 mm，控制周期 10 ms，线材子步最大 2 ms。离散线有质量、重力、阻尼、弯曲与可伸长约束，按有限线段最近点解线间、器械和针体接触，按高度场解垫面接触。器械边界取两侧杆、腕、双钳叶的八个胶囊体。针体有 24 段。末端相连的线段和针尾在共用端帽范围内按相邻段处理。接触代理与 CAD 网格有差别。
- 假设送线器有 250 mm 线材，按需放线、收余量并调整离散节点数。已放下的外露跨针段保留静长，孔口作固定导向，针道沿实际针尾轨迹保留。外露时按末段约束力给自由针施加反向载荷，上限 0.2 mN，针尾处于通道时用等效弹簧。器械运动边界单向作用于线，未模拟马达或关节受到线材反作用后的柔顺变形。
- 以下描述对应 `--pad original`。S7 的切口垫使用原场景高度场。S8 单独初始化在假定卸针、两端由理想送线夹接管的状态，传递过孔位置，重新离散自由端及跨针段。两段不是连续的材料状态。S8 采用 21 个横截面的降阶弹性垫、线材接触与摩擦，先拉紧、两次绕线、对拉、松手。没有锁死结点。切口宽度在指定高度计算，0.65 mm 是模型限位。没有验证双臂自行抓线、结型和长期保持，也没有实物精度结论。[S8 模型](S8.md)
- 独立验收从日志重算所有针尖和针尾过面时刻、关节积分、夹持载荷和双目标记残差。按原始双目投影逐周期比较两臂钳尖和腕部，另做每种持针方向 24 张分割图检查。每 16 周期和末帧保存一次实际线坐标，逐帧复算非相邻线段距离，沿线最多每 0.05 mm 检查中心和两圈半径采样。子步另记接触代理间隙，正间隙统计截至 0.05 mm。未做全网格连续碰撞检测。检验只覆盖外露自由段，孔口导向和指定通道另算。

## 换机复核

从私有仓库完整克隆或解压 ZIP，保留目录结构。离线入口为 `review/index.html`。默认双目中，右侧 UR5e 进针，左侧 UR5 拔针。整机图朝向底座，左右相反。外部视频复用每 16 个控制周期的仿真状态和末帧，用模型重绘整机与垫面近景。仅整机视角按基座所属链着色。逐针页面保留双目原图和时间索引。页面加入了视角切换，文件哈希见 `review/manifest.json`。原导出页面的哈希仍在历史试验报告中。

装有 uv 或 CPython 3.11 和 venv 的 Ubuntu 桌面上运行 `bash setup.sh`。脚本在仓库内建立 `.venv`，按 `requirements.lock` 安装依赖，检查资源并推进到首次双目曝光。Ubuntu 如缺少系统库，可安装 `libgl1 libglfw3 libegl1 libx11-6 fontconfig fonts-noto-cjk xdg-utils ffmpeg`。使用显卡对应的 OpenGL 驱动。在 ZIP 内直接打开 HTML 会丢失相邻媒体文件，请先完整解压。

```bash
bash run.sh s1
bash run.sh s7
bash run.sh s7-left
bash run.sh s8
```

S8 独立启动默认使用随场景保存的 12 个过孔位置。完成自己的 S7 后按 K 可切换到本次过孔位置。两者均假定送线夹接手，无法说明双臂已实现自动打结。原始开发资料在场时默认使用开发路径。要在开发机复核换机模式，先运行 `export AUTOSTITCH_PORTABLE=1`。

以下命令在 Ubuntu 复算历史安装，无需原包。核验等高布局时将两处循环中的 `flags=(--installed)` 改为 `flags=(--installed --layout upright)`，并在复核模块中加入 `suture_motion`。首次 Numba 编译会较慢。无桌面重算使用支持 EGL 的显卡驱动。复算只写本机新目录，原始仿真记录未随仓库分发。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 AUTOSTITCH_PORTABLE=1
.venv/bin/python -m pytest -q -rs tests
out="runs/portable-$(date +%Y%m%d-%H%M%S)"
for hand in right left; do
    flags=(--installed)
    if [[ "$hand" == left ]]; then flags+=(--left-drive); fi
    MUJOCO_GL=egl .venv/bin/python -m evaluation.suture --out "$out/$hand" "${flags[@]}"
    for check in suture_audit thread_audit handedness; do
        MUJOCO_GL=egl .venv/bin/python -m "evaluation.$check" "$out/$hand"
    done
done
.venv/bin/python -m evaluation.tie "$out/tie" --from-run "$out/right"
.venv/bin/python -m evaluation.tie_audit "$out/tie"
```

缺少原始资料时，6 项原始 CAD、场景或库存对照测试明确跳过。X11 窗口测试另需 `xdotool` 和 `xwd`，可用 `AUTOSTITCH_TEST_X11=1` 启用。静态媒体完整性可用 `python3 -m evaluation.portable_review review` 单独检查。

## 原包开发机复算

以下步骤需要本地原包和非隔离展开目录。原机记录保存在 `runs/installed`，新试验请用新目录。汇总和外载对照页另需相应的外载及滑脱试验记录。

```bash
out="runs/replication/$(date +%Y%m%d-%H%M%S)"
set -e
export OPENBLAS_NUM_THREADS=1
mkdir -p "$out"
.venv/bin/python "$HOME/research/AutoStitch-Sim/tools/verify_scene.py" > "$out/scene.json"
MUJOCO_GL=egl .venv/bin/python -m evaluation.installation "$out"
for hand in right left; do
    flags=(--installed)
    if [[ "$hand" == left ]]; then flags+=(--left-drive); fi
    MUJOCO_GL=egl .venv/bin/python -m evaluation.suture_optics --out "$out/optics-$hand" "${flags[@]}"
    MUJOCO_GL=egl .venv/bin/python -m evaluation.suture --out "$out/$hand" "${flags[@]}"
    for module in suture_audit thread_audit handedness pad_clearance ownership suture_movie suture_review; do
        MUJOCO_GL=egl .venv/bin/python -m "evaluation.$module" "$out/$hand"
    done
done
.venv/bin/python -m evaluation.tie "$out/tie" --from-run "$out/right"
.venv/bin/python -m evaluation.tie_audit "$out/tie"
./run.sh s8 --export "$out/tie"
.venv/bin/python -m evaluation.full_demo "$out"
.venv/bin/python -m evaluation.contact_review "$out"
.venv/bin/python -m evaluation.installed_report "$out" "$out/report.json"
./run.sh full-demo "$out/full.mp4"
```

## 本机核验

下表和媒体对应历史安装。汇总见 [INSTALLED_EVIDENCE.json](INSTALLED_EVIDENCE.json)。每项为一次确定性仿真，不表示成功率。工具和屏幕身份独立核对。两套试验的原始左眼、右眼中均为 UR5 在左，UR5e 在右。S1、S2、S25、S7 和 S7 左手持针版在本机桌面实际启动，两个 S7 自动窗口分别进入 Drive R 和 Drive L。完整控制轨迹在 EGL 下运行。

| 项目 | UR5e 持针进针 | UR5 持针进针 |
|---|---:|---:|
| 仿真时间 | 277.46 s | 277.23 s |
| 交回次数 / 双臂同时无夹持周期 | 3 / 0 | 3 / 0 |
| 双目曝光次数 | 15 | 14 |
| 针尖、针尾过面次数 | 12、12 | 12、12 |
| 针尖相对规划交点最大偏差 | 0.176 mm | 0.092 mm |
| 针尾相对针尖过孔最大偏差 | 0.415 mm | 0.167 mm |
| 两臂中最大 RCM 偏差 | 0.00476 mm | 0.01661 mm |
| 机械代理最小间隙 | 4.000 mm | 4.000 mm |
| 器械远端网格顶点最小垂直垫面间隙 | 1.028 mm | 1.363 mm |
| 钳尖在左、右眼的最小水平间隔 | 182.15、183.44 px | 183.94、185.28 px |
| 外露线独立复查的中心采样数 | 1,853,479 | 1,895,551 |
| 独立检查的线与垫面最小间隙 | 0.05586 mm | 0.05302 mm |
| 线与器械代理发生接触的周期数 | 4,523 | 4,424 |
| 线与针体代理发生接触的周期数 | 11,987 | 12,161 |
| 峰值局部绝对应变 | 11.15% | 13.60% |

两套 S7 的子步接触检查均无负间隙。两套记录也都未触发自由段自接触。自接触另由 S8 和交叉线段单测验证。S7 峰值针尾张力分别为 0.115、0.114 mN。双眼一起水平偏移 ±3 px 会改变控制修正量，遮挡右眼时两套控制器都报告 Optical stop。

完整录像为 1600 × 900、50 fps、94.14 秒。S7 原始分段录像为 25 fps，S8 原始分段录像每 30 ms 一帧。合并时按时间戳采样到 50 fps，两个物理阶段之间有 5 秒文字说明。视频通过解码检查。两个逐针页面分别有 21 个动作入口，链接 15 和 14 组原始双目曝光。共 56 项自动化测试通过。S2 换位后执行双臂取景共 991 个控制周期，结束时四个钳尖在两眼均可见。

### 拉紧和绕线

`runs/installed/tie` 为默认 UR5e 持针结果的后续试验，数据与 `contact` 一致。初始三个截面的开口为 9.030、9.239、9.522 mm。无外载试验共 118,000 个子步，复查 591 个状态和 959,581 个中心采样位置。子步候选最小线间间隙 0.0237 mm，独立复查垫面最小间隙 0.0791 mm，峰值局部绝对应变 10.70%。松手后仍有 10 对线端段接触。仅凭交叉或几秒保持不能判定稳定结型。

| 记录 | 线间摩擦系数 | 峰值外载 / 截面 | 最后有效时刻 | 三处开口 mm | 观察 |
|---|---:|---:|---:|---|---|
| contact | 0.40 | 0 | 17.70 s | 0.650、0.650、0.709 | 无载保持 |
| contact-left | 0.40 | 0 | 17.70 s | 0.650、0.650、0.650 | 另一穿针方向，无载保持 |
| contact-stress | 0.40 | 4 mN | 18.27 s | 7.264、6.105、7.696 | 线端抽出，失败 |
| contact-slip | 0.36 | 4 mN | 20.25 s | 2.903、2.244、3.009 | 仍接触，开口增大 |
| extra | 0.40 | 0 | 17.70 s | 0.650、0.650、0.698 | 第二次多绕一圈，峰值应变 23.73% |
| extra-stress | 0.40 | 4 mN | 20.25 s | 6.111、5.665、6.586 | 线端间接触消失，失败 |
| reverse-stress | 0.40 | 4 mN | 17.34 s | 5.080、2.865、5.460 | 第二次改为 +3π，线端抽出 |
| extra-slip | 0.36 | 4 mN | 17.97 s | 7.139、5.323、7.544 | 线端抽出，失败 |

外载、摩擦、第二次绕线角度和末段对拉目标可通过 `evaluation.tie` 的 `--stress-mn 4`、`--mu 0.36`、`--turn -5`、`--cinch-mn 4` 分别设置。默认第二次绕线角度为 −3π，最后对拉目标为 1 mN。控制台和窗口的参数仅用于仿真对照。不同摩擦条件下滑脱次序并非单调，数值收敛、夹持条件和材料参数仍待核验。

### 开发中失败和重测

保留本机 `runs/leftdev` 的试验记录。直接换位出现 UR5e 前臂和腕部自碰，改用肘外展逆解。b1L 在首次交回时掉针，加入回交前的二次视觉校正。c1R、c1L 在外露线与垫面接触时存在子步重叠，c2 增加接触迭代并处理刚出孔的短段。d1 在针尾穿入导向处把连接端误判为外来接触而中止。d2 按端帽半径处理拓扑相邻，保留非相邻段接触和负间隙停机。初次左手回放导出曾错误替换动作名的首字母，已改成只变换动作后缀并重导出。

S8 初次右手几何试验 `tie-initial` 的子步候选间隙最低 −0.00422 mm，判为失败。更新求解器后每子步重新构建接触候选并追加法向约束，保留相同线径和间隙判据。所有试验的完成标记只说明是否跑到规定时刻。负间隙、抽线或切口重新打开都要单独判断。

另外在相同的 13.05 s 物理状态下，分别把最后对拉的目标在 0.8 s 内升至 2、4、6、8 mN。沿用 0.40 摩擦和每截面 4 mN 的外载。到 20.25 s 时，最大开口分别为 6.56、6.92、5.02、5.54 mm。对应的局部绝对应变峰值为 27.4%、39.3%、74.4%、68.6%。后两组虽仍有线端接触，但应变过大，未用来替换默认结果。该组探索记录在 `runs/leftdev/test-cinch.log`，只有末态与区间统计，未作为逐帧验收记录。后续需要更可靠的换抓和结型、材料辨识与受载重复试验。

对默认无外载录像另用交互程序的 `checked_advance` 每次推进 200 个子步。一次复算在 80,000 子步后进程中止，完整重跑至 118,000 子步。每次推进后的线节点坐标、节点数与切口位移均和保存状态逐元素一致。记录在 `runs/installed/live_check.log`。核验只比较物理状态，窗口运行耗时随硬件负载变化。
