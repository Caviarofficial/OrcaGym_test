# OrcaGym × LIBERO 操作任务试点

打开柜子中层抽屉、把黑碗放到盘子上这两个任务使用同一台 Panda 机械臂。场景、任务目标、原始示范、初态、依赖和回放代码都在本包里。首次准备环境和运行 MuJoCo 均可离线完成。

## 运行

先完整解压到有写权限的本地目录。Windows x64 在 PowerShell 中运行第一行。Linux x86_64 在解压目录运行第二行，双相机回放需要可用的 OpenGL/EGL 图形驱动。

```powershell
.\run_offline.ps1
```

```bash
bash run_offline.sh
```

两条命令均默认执行两个任务的 `demo_1`。首次运行会校验文件、用随包 CPython 3.11.15 创建独立环境、从本地 wheel 安装依赖，再应用 robosuite 1.4.1 的 MuJoCo 3.12 接口适配。结果和双相机 GIF 写入 `runs/core-mujoco/demo_1/`。默认示范中，原版和 OrcaGym 的成功步应分别为 128 和 77，最大广义位置差为 0。

可选回合号为 0 至 49。Windows 通过 `-Episode 0` 选择，Linux 通过 `bash run_offline.sh core-mujoco 0` 选择。`demo_0` 中碗落盘的原始示范在这套固定版本下未满足任务目标，程序应保存失败结果并以非零状态退出。`references/` 提供已有对照结果。

Windows x64 和 Ubuntu 24.04（WSL2，x86_64）已分别用随包依赖完成双相机回放。两次结果分别在 `references/win-offline-replay.json` 和 `references/linux-offline-replay.json`。Linux 适配会在包内虚拟环境中把关节类型转为整数进行比较。

Euler 验证需要松应提供可在目标 GPU 上创建世界的 `orca.euler.SolverMujocoSingleWorld`。在同一环境安装兼容运行时后，Windows 选择 `-Backend euler`，Linux 运行 `bash run_offline.sh euler 1`。单步检查可用同一环境的 Python 运行 `pilot/probe_euler.py --bundle pilot --backend euler`。完整回放沿用 LIBERO 的 BDDL 成功判据。

## 资产和数据

| 路径 | 用途 |
| --- | --- |
| `pilot/` | 两份可直接加载的相对路径 MJCF、96 个共用网格和纹理、BDDL、示范 1 的动作与初态，以及环境接口 |
| `catalog/` | 9 个独立模型 ZIP、各模型预览、总览图、文件清单及校验值 |
| `datasets/` | 两份固定版本的原始 HDF5，各 50 段示范。含动作、状态、奖励、结束标记、桌面与腕部相机图像 |
| `references/` | 两套官方评测初态的 NumPy 副本、数据索引、MuJoCo 对照结果与 GIF，以及 Euler 初始化记录 |
| `source/LIBERO/` | 固定提交的环境代码、两个任务的原始 BDDL、原版评测初态和运行所需源资产 |
| `runtime/` | Windows 与 Linux x64 的 CPython、哈希锁定依赖和本地 wheels |
| `notices/` | 源码许可证、原始数据集卡、Python 及依赖来源记录 |
| `manifest.json` | 交付文件的相对路径、字节数和 SHA-256 |

官方评测初态与示范第 0 帧是两种输入。复现原始示范时，使用该段 HDF5 自带的场景 XML 和首帧状态。评测初态的每行有 79 个数，顺序是仿真时间、41 个广义位置、37 个广义速度。

## OrcaLab 资产准备

`catalog/preview.jpg` 可按图选模型。Panda 包含机械臂、夹爪和底座；柜子保留三个抽屉关节，炉子保留开关关节。每个模型 ZIP 的根目录有一个入口 XML。单模型包把根物体平移到原点，保留网格尺度、局部姿态和关节定义。复现基准时使用 `pilot/` 里的原场景，它保留了整桌布局。

松应资产库文档说明，机器人适配工具可接收 URDF/MJCF 文件夹或压缩包；`catalog/panda.zip` 可用于该入口的导入联调。物件包可独立交给场景编辑或资产审核。本次验收覆盖本地 MJCF 编译与步进，平台内导入、订阅和上架状态另行确认。[松应资产库基础操作指南](https://github.com/openverse-orca/OrcaDocs/blob/d72590d0809a9009aee938b56fe4f583c52eeae8/操作指南/资产库基础操作指南.md)

Panda 的 50 个 OBJ 文件带有历史 `mtllib` 引用。robosuite 1.4.1 的原版 wheel 未随附这些 MTL 文件，预览和回放使用入口 MJCF 中的材质定义。导入时请选择模型 XML。

## 来源

LIBERO 源码提交为 `8f1084e3132a39270c3a13ebe37270a43ece2a01`，示范数据版本为 `f13aa24a3da8c43c7225569f28c562979fa0e35a`。数据集卡标注 Apache-2.0。LIBERO 与 robosuite 源码附各自的 MIT 声明。`catalog/files.csv` 可追溯模型所用网格与纹理的来源和校验值。资产库公开分发第三方美术原件前，按来源核对授权，尤其是 TurboSquid、扫描物件、品牌包装与机器人外观。[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [示范数据](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a) · [robosuite](https://pypi.org/project/robosuite/1.4.1/)
