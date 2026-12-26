# 固定双目内窥镜

## 操作

```bash
./run.sh s1 --view scope
./run.sh s2 --view stereo
```

数字 0 看镜杆、支架、器械与训练垫。数字 9 在同一帧并排显示左眼和右眼。F11 和 F12 分别看左眼和右眼，F8 隐藏状态条。F1 看整机，F5 回到双腕观察相机。鼠标只改变外部观察视角。黑边用于保留传感器宽高比。

新开 S2 时默认世界系、低速。按 2 选右臂 UR5e，保持默认速度，按住 A 约 4 秒，松手后看两眼中的工具点。右臂沿世界系 −X 运动，画面中向右移动。R 复位。眼别和手别相互独立。不要用 S1 单关节模式做这项 RCM 检查。

## 来源和边界

以当前 VisionRegrasp/input/ScopeOblique.ttt 的 FixedStereoScope 为装配基准，取 VisionCycle/report/two7/calibration.csv 的相机顺序和矩阵。镜架有桌夹、底脚、立柱、弯头、横梁、支臂、握持环和束带。原场景中两个完全重合的 L4_visual_ECM 副本只画一次。L4_respondable_ECM 三个凸件分别进入距离检查。夹具随原场景 BenchTop 顶面 0.576 m 放置。两臂各自的安装立柱上表面仍为 0.51465 m。双臂链、复位值、端口、控制器阈值均未改动。训练垫只有原场景的静态可视网格，无碰撞、接触力、形变或穿刺模型。

郭博皓目录下的 3.DVRKSurRob/dVRK-suturing.ttt 与 7.SimEnvorment/dvrk-vrep-master/V-REP_scenes/dVRK.ttt 的 ECM 可见网格和三块碰撞网格，与当前场景对应的顶点和索引逐字节相同。可见网格为 308 顶点、612 三角面。7.SimEnvorment/dual_DVRK_ARM_new_instrument_with_shell.ttt 的两个传感器别名均为 sixRingRecordingSensor，没有这套 ECM。外部场景仅做零件比对，不加载其机械臂、传感器外参或脚本。日常运行无需挂载 DATA。

双眼分辨率均为 1080×960，水平视场 60°，MuJoCo 垂直视场约 54.334°，裁剪范围 0.01–2 m。按 launch.lua 的别名顺序取左、右眼，分别与场景对象矩阵核对。两眼中心距离 5.05864 mm，保留两眼的 Y、Z 偏差。夹环轴线向世界 −Y 偏离竖直向下 30°。沿该方向，双目中心比镜体可见末端靠前约 22.18 mm。保留此场景定义，未把虚拟相机移到可见端面。无实物标定或手眼精度结论。

## 本地复核

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m simulation.scene_geometry "/media/krist/DATA/郭博皓"
MUJOCO_GL=egl python -m simulation.views "runs/s1/views-$(date +%s%N)"
MUJOCO_GL=egl python -m evaluation.scope "runs/scope/verify-$(date +%s%N)"
AUTOSTITCH_TEST_X11=1 python -m pytest -q tests
python -m evaluation.edges
```

前述外盘比对命令只读两个已锁定哈希的 TTT 文件。解析器只适用于当前版本，读取数据块，不启动 CoppeliaSim。原始相机图与调试标记图分开保存。像素从左上角第一个像素中心 (0,0) 起算，按 vision_run.m 转换为零基索引。三点渲染自检只用于核对仿真投影。

| 2026-12-26 本机检查 | 结果和证据 |
|---|---|
| 基准复算与外盘比对 | runs/scope/verify.log、mesh-check.log |
| 6 个标志点投影 | Wound_R1 至 R3 各渲染两眼，最大偏差 0.10438 px。见 runs/scope/pixel-check/result.json |
| 右臂闭环入镜 | 400 个 10 ms 控制周期与 40 个制动观察周期。右臂 TCP 在右眼的横坐标由 −48.05 变为 107.96 px。两臂最大 RCM 垂距 0.000029 mm 以内，最小代理间距约 6.00 mm。见同目录 motion.jsonl、initial 与 moved |
| 桌面显示 | runs/scope/stereo-x11.log，953 帧覆盖并排、左眼、右眼、镜架、整机和双腕。截图在 runs/display/scope-*-full.png |
| 回归 | runs/scope/final-tests.log 共 20 项通过，含 X11。edges-with-ecm.log 的自碰、臂间、工作台、内窥镜各 50 组通过。fk.log 两臂各 1000 个 FK/J 通过，保留 14337 个排除候选。worst.log 复测 12 个旧批次最坏目标。未重跑 3000 个闭环目标 |
| 初次失败和修正 | runs/scope/pytest.log 保留 1 项失败。原 160 mm 导向座测试起始姿态的夹爪已穿过新台面。先从正常复位姿态检查台面拦停与反退，再在 S1 工装中将两侧第二轴分别调整 +0.1 和 −0.1 rad 以检查导向座。碰撞和阈值全程保留。复测见 pytest2.log、final-tests.log |

后续优先用两眼分别核对两片夹叶和训练垫标志点，记录全程可见性、遮挡和像素位置。若需要让两把器械起步时都进入共同视野，应单独验证受 RCM、行程与间距约束的准备动作，保留现有复位姿态供对照。实物尺寸和标定需要独立证据。
