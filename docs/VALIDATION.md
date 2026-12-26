# 复核与复现

所有命令在 Git 仓库中运行。使用 source .venv/bin/activate 激活开发环境，export OPENBLAS_NUM_THREADS=1 固定数值库线程数。运行终端不需要 sudo、ROS 或硬件。

## 资料副本和隔离

本机只读副本位于 ~/research/AutoStitch-Sim，按 SHA256SUMS 逐条校验。独立展开目录为 ~/research/reference-expanded。tools/restore_layout.py 默认不复制隔离树。服务端不提供任何机器人网络和硬件接口。资产读取使用路径白名单与 SHA-256 校验，拒绝隔离资产哈希。归档数学复算在临时目录单独运行。需要重建工作区时，按交接包 START_HERE.md 操作到新空目录，不覆盖既有副本。

若需要全新环境，用已有 Python 3.11 运行以下命令。

```bash
python -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.lock
.venv-check/bin/python -m pip check
PATH="$PWD/.venv-check/bin:$PATH" bash validate.sh "runs/s0/check-$(date +%s)"
```

S0 资产回归需保留本机 runs/s0/verify_assets.json。新仓库首次使用 bash check.sh runs/s0，已存在时必须指定新的结果目录。S1 画面由 MUJOCO_GL=egl python -m simulation.views runs/s1/new-views 生成。新目录不能预先存在。模型生成的 mesh.json 记录每个网格来源、缩放、去退化前后面数和范围。

## 运动测试

运行 README 中的主评估以及连续、边界、方向测试。初始关节位置从当前 starts.csv 第一行得到，叠加本项目数值求解的装配净距修正，见 simulation.fit_reset。禁止使用注册到 start 7 的跃迁。采样固定 seed 260909 和 16 个工作进程，改变进程数会改变随机子流。FK/J 在整个关节盒内分层采样，逐项记录候选排除原因。控制组采用初始可行域附近的小步随机延拓，校核端口和两臂之间的间距。运动列仅把期望位姿与夹爪开度送入控制器。评估端使用独立矩阵连乘和 MuJoCo site 反馈。控制组覆盖的是局部运动，不能外推为完整工作空间的可达率。

主评估按左臂、右臂、双臂输出。metrics.csv 和 summary.json 包含各组数量与最大误差，雅可比列为误差相对允许值的比率。各 worker 保留构型、见证状态、目标和失败原因。用 python -m evaluation.replay 传入主评估目录，重新运行最坏目标，记录各物理步的关节反馈、求解状态及误差。步长 2 ms，控制周期 10 ms。只对演示装配、复位和独立静态核验直接设位，闭环用速度积分。碰撞以专用几何代理判定，逐步检查中点和终点，并加相对位移上界。运动与夹爪列均受限，距离约束使用双臂共同梯度。解析 FK/J 与 RCM 不调用 MuJoCo。

交互测量用 ./run.sh s2 --benchmark 自动输入，启动后不要手动按键。三段各 62 秒，前两秒预热。用 python -m evaluation.performance 传入窗口输出目录。统计中的响应指输入到仿真状态首次提交显示缓冲区的时间，包含渲染等待。与显示器真实光学延迟有差别。GPU 数据为整卡采样。人工复核时从 README 中自行选择操作顺序。实物一致性、手感、真实安装、刀具及盘传动均需另行确认。

## X11 窗口显示复核

在这台 NVIDIA 单显示提供器的 X11 桌面上，强制 PRIME 转发会出现窗口全黑、内部截图正常的情况。run.sh 现在沿用桌面 GLX 设置。鼠标按 MuJoCo 3.17 的五参数接口处理，左拖旋转，右拖平移，向上滚轮拉近。

桌面复核命令为 `AUTOSTITCH_TEST_X11=1 .venv/bin/python -m pytest -q tests/s1/test_display.py`。需要 xdotool 和 xwd，测试会短暂打开 S1，并且只读取测试进程的窗口。它检查交换缓冲后的窗口像素，单靠 runs 内的 window.png 不能证明桌面已正确显示。
