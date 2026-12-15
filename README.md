# LIBERO on Orca

项目将 LIBERO 的任务、动作、观测和判分协议接到 Orca 产品栈，并用 RoboCasa365 的开抽屉任务做独立的接口预研。

| 阶段 | 已验证的成果 | 复现与结果 |
| --- | --- | --- |
| 初始试点 | 两个 LIBERO-Goal 任务的示范逐步回放和 MJCF 资产导出 | [试点运行](#从源码运行) · [资产交付](ASSET_HANDOFF.md) |
| 第二阶段 | 候选评测移除了对外部 robosuite 包的运行时依赖，使用 OrcaGym 随包控制器和 MuJoCo CPU。四套件 40 项任务各跑 2 个种子 | [接入方案](第二阶段接入方案.md) · [复现命令](stage2/README.md) · [双种子记录](stage2/四套件双种子记录.md) |
| 第三阶段 | 80 条 CPU 回归、两个 OrcaLab 原生场景的在线 Panda 控制与判分、Linux 虚拟显示器下的双相机原始取帧 | [接入方案](第三阶段接入.md) · [实施与复现](stage3/README.md) · [交付审计](results/stage3/delivery-audit.json) · [第 5–7 点验收](results/stage3/chapter3-audit.json) |
| RoboCasa365 | 原版 OpenDrawer 用零动作完成一次仿真步，记录动作和观测接口 | [单步冒烟结果](results/robocasa/open-drawer-smoke.json) |

## 第三阶段最新结果

- **步进与覆盖**。抽屉和碗盘试点均验证了 CPU 单步 0.002 秒和每次控制 25 个子步。四套件 40 项任务各用 2 个种子完成 CPU 回归。第三阶段首次回归为 33/80，与第二阶段的 34/80 有 79 条试次结局一致。 [CPU 回归](results/stage3/cpu-regression.json) · [80 条试次覆盖](results/stage3/chapter3-trial-coverage.json)
- **在线控制与判分**。两个 OrcaLab 试点接通了 9 个 Panda 执行器，完成 750 次单步请求后的力矩和状态核对。修正布局的 42 组静态接触和判分均与参考一致。四条在线固定动作示范中，最新对照仍有一条抽屉漏判和一条碗盘误判。 [在线控制与示范验收](results/stage3/chapter3-audit.json)
- **原始双相机**。两个试点均在 Linux Xvfb 下取得单步请求后的桌面与腕部原图，各 8 对、256 × 256 RGB。取帧前后可读回相同的运行时状态，图像仍缺少渲染端提供的物理子步确认。 [双相机复现记录](stage3/README.md#碗盘双相机的跨运行复验)

**正式评测当前使用 MuJoCo。** Euler 实际步进、在线示范结果对齐和正式双相机同步仍待验收。原始图像、轨迹、数据集、权重、安装包和完整资产包保存在外置资源盘。

## LIBERO-Goal 初始试点

用 Panda 机械臂回放两个 LIBERO-Goal 操作任务。LIBERO 解析 BDDL、将七维动作转换为执行器控制量并判定任务是否完成。OrcaGym 推进物理仿真，每个控制步包含 25 个物理步。下图左侧是桌面视角，右侧是腕部视角。

| 打开中层抽屉 | 把黑碗放到盘子上 |
| --- | --- |
| ![抽屉回放](results/core-mujoco/demo_1/open_the_middle_drawer_of_the_cabinet.gif) | ![放碗回放](results/core-mujoco/demo_1/put_the_bowl_on_the_plate.gif) |
| 第 128 步成功 | 第 77 步成功 |

Windows x64 和 Ubuntu 24.04（WSL2）均已完成 MuJoCo 回放。以上为固定示范 `demo_1` 的结果，两项任务与 LIBERO 原版逐步对照的最大广义位置差均为 0。`demo_0` 中的放碗任务在两端均未成功。Euler GPU 入口已接入，当前测试环境缺少松应的 `orca.euler`，实际 GPU 物理步数为 0。

[MuJoCo 对照](results/core-mujoco/demo_1/replay.json) · [失败样例](results/core-mujoco/demo_0/replay.json) · [Euler 初始化记录](results/euler/demo_1/replay.json)

## 从源码运行

需要 Git、uv 和支持 OpenGL 的运行环境。首次运行从上游获取固定版本的 LIBERO 源码和示范。Windows 在仓库根目录打开 PowerShell。

```powershell
$cacheRoot = Join-Path $env:LOCALAPPDATA 'orca-libero-pilot'
$source = Join-Path $cacheRoot 'libero-source'
$runtime = Join-Path $cacheRoot 'venv/Scripts/python.exe'
uv venv --python 3.11 (Join-Path $cacheRoot 'venv')
uv pip install --python $runtime -r requirements.txt
git init $source
git -C $source fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
git -C $source checkout --detach FETCH_HEAD
& $runtime .\prepare_runtime.py
.\run.ps1 -Backend core-mujoco
```

Linux 从仓库根目录执行以下命令。无显示器时可给 `run_pilot.py` 添加 `--no-cameras`。

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
export ORCA_LIBERO_CHECKOUT="$HOME/.cache/orca-libero-pilot/libero-source"
git init "$ORCA_LIBERO_CHECKOUT"
git -C "$ORCA_LIBERO_CHECKOUT" fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git 8f1084e3132a39270c3a13ebe37270a43ece2a01
git -C "$ORCA_LIBERO_CHECKOUT" checkout --detach FETCH_HEAD
python prepare_runtime.py
python prepare_demos.py --episode 1
python run_pilot.py --backend core-mujoco --output runs/demo_1
```

`prepare_runtime.py` 在虚拟环境内适配 robosuite 1.4.1 与 MuJoCo 3.12 的绑定。选择 `orca` 使用 OrcaGymLocal，选择 `core-mujoco` 或 `euler` 使用单世界求解器。Euler 需要另装与 CUDA 兼容的松应运行时。在同一 Python 环境先运行 `python probe_euler.py --backend euler`，再运行 `python run_pilot.py --backend euler`。

## 场景与单模型导出

准备好上述环境后，运行以下命令生成相对路径场景包和 9 个单模型 MJCF 包。Windows 可用上面的 `& $runtime` 调用虚拟环境中的 Python。

```bash
python scene_bundle.py runs/scenes.zip --episode 1
python export_catalog.py runs/scenes.zip runs/catalog
```

![九个模型预览](results/asset-preview.jpg)

独立模型已通过本地 MuJoCo 编译、渲染和步进。第三阶段已验证九项资产的 OrcaLab 本地导入和两张试点布局的保存与重开。原始模型、示范和平台依赖从各自上游获取。完整离线包单独交付，`run_offline.*` 和 `verify_assets.py` 在解压后的离线包中运行，`build_handoff.py` 需要预先备好的数据、源码和依赖目录。[离线包说明](ASSET_HANDOFF.md) · [离线验收记录](results/handoff-acceptance.json)

## 上游

[OrcaGym](https://github.com/openverse-orca/OrcaGym) · [LIBERO 源码](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) · [固定版本示范](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal) · [robosuite 1.4.1](https://pypi.org/project/robosuite/1.4.1/)
