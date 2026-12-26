# S0 自动核验通过，人工待签收
Ubuntu 本地，命令在仓库根目录激活 .venv 后执行。bash check.sh runs/新编号 重新生成五份报告。原始结果在 runs/s0。693 个哈希通过，资产 304 个网格的 37 个警告与清单一致，13 个归档链接未解析。1758 条记录，RCM 最大日志差 4.40933e-11 mm，注册跳变禁止回放。两型号各 1001 组。two7 1757、back7 1135、两个 149 行工况通过。verify_kinematics.json 仅隔离存档，不作为验收证据。
bash validate.sh runs/新编号 在主环境与由 requirements.lock 离线重建的 .venv-repro 均通过 3 项测试。见 final、final-repro 下的 EGL 图像与深度。系统 Python 缺少 numpy，使用独立 3.11。系统缺少 glxinfo、eglinfo，直接检测 EGL renderer 为 RTX 4060。
__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia python -m simulation.smoke --viewer
鼠标左键拖动，空格暂停/继续，关闭窗口退出。首次自动退出遇段错误，修复为等待 viewer 线程结束。Mesa 驱动警告和未触发拖动的尝试保留在 window*.log。window6.log 记录 NVIDIA 下 1552 次同步、拖动和暂停恢复，退出码 0。
