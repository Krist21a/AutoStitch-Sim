# MuJoCo 派生场景

本目录仅供获授权的课题组成员在私有仓库内进行离线仿真复核。包含自研带壳适配器的精确运行网格。请勿公开、转发或用于临床。源 CAD、原始场景文件、标定文件、真机数据和原始日志均未纳入。

- `installed.xml` 用于当前装配。操作者左手 UR5 在 +X，右手 UR5e 在 −X。`reference.xml` 保留同一仿真基准的原装配，供对照阶段使用。两个 XML 共用 120 个相对路径网格。完整操作请用项目根目录的 `run.sh`，直接加载 XML 只有基础台架，针、线、控制器和接触由 Python 加载。
- `mechanism.json` 只含仿真运动学、关节限位、端口、模型和操作者绑定。`workpiece.npz` 含切口垫高度场、定位点、针三角网格和标记、对照安装复位关节量，以及默认 S7 已核验的 12 个针尾过孔位置。双目内外参由 XML 两个相机反算。未引入历史标定。
- `manifest.json` 列出依赖文件的 SHA-256 和导出时的配置。运行时核对清单及配置。对照试验读取仿真输入的实际哈希，派生场景运行记录与原始包运行记录分开核验。
- 有授权原包的开发机可运行 `python -m evaluation.export_scene 新目录 --right-run runs/installed/right` 重新导出运行文件。脚本只接受验收通过的三针孔位，检查相机反算值，拒绝原始文件哈希。许可证和此说明单独维护。

## 来源

UR5 与 UR5e 模型派生自 [Universal Robots ROS 2 Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/b8de82c3158ee0054d13e33bf4419806996674a1)，保留 [BSD-3-Clause 许可](licenses/UR-LICENSE)。器械模型派生自 [JHU dvrk_model](https://github.com/jhu-dvrk/dvrk_model/tree/90472a933995acaa88d84eb5c58aeee4cd17e9f3)，保留 [MIT 许可](licenses/dVRK-LICENSE) 和 [来源记录](licenses/SOURCE.json)。自研适配器与课题组场景按内部科研资料管理，第三方许可仅适用于对应部分。
