# 第三阶段实施记录

范围为 [第三阶段接入方案第三节](../第三阶段接入.md)。当前运行配置为 OrcaGym 26.10.2 CPU 刚体与 EGL 相机，参考环境仍用固定的 LIBERO 原版。代码和方法在仓库，大文件与逐条验收证据在外置盘。

## 评测入口和冻结输入

`trials.json` 含四套件各 10 项、每项两个种子的 80 条试次。生成时逐项核对上游任务顺序、原初态文件、原版和第二阶段 CPU 的实际轨迹首状态，登记两侧共 160 份轨迹的 SHA-256。策略权重、归一化、视觉骨干、评测配置及固定家具位姿也有校验值。评测入口按套件、任务、种子选择相同输入，分别调用参考与候选环境，保留各套件的配置分母、成功和执行错误。

```bash
R="${ORCA_RESOURCES:?请设置 ORCA_RESOURCES 为资源目录的绝对路径}"
S="$R/stage2"
T="$R/stage3"
C="$S/candidate/bin/python"
export MUJOCO_GL=egl PYTHONNOUSERSITE=1
export HF_HOME="$S/hf-cache" HF_HUB_OFFLINE=1
export ORCA_LIBERO_CHECKOUT="$R/libero-source"
export ORCA_LIBERO_CACHE="$R/demo-cache"
export ORCA_LIBERO_DATASETS="$R/datasets"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$C" -m stage3.inputs "$R"
"$C" -m stage3.evaluate "$R" candidate --output "$T/qualified-candidate"
"$C" -m stage3.evaluate "$R" reference --suite libero_goal --seed 0 \
  --task put_the_bowl_on_the_plate --output "$T/check-reference"
```

## CPU 接口和判分

[候选环境](../stage2/candidate.py) 使用可注入的世界、控制器和相机工厂。[CPU／Euler 兼容实现](../stage2/physics.py) 持有 MuJoCo 模型与状态、模型地址映射、动力学查询、关节控制和渲染器。[任务判分](goals.py) 读取命名位姿、关节和接触；保持原版自由度顺序，保留旧诊断脚本使用的显式宿主访问。观测和判分子步随候选轨迹记录，已有第二阶段轨迹始终可用。

同状态判分对照覆盖 80 份复位及 722 个状态样本。探针包括关节阈值两侧、碗盘悬空和偏心、区域边界、复合任务部分完成等。书本与收纳盒的两类边界样本暴露了原先把世界坐标比较改写成相对距离比较时的浮点舍入差异；恢复固定版上游的运算顺序后，两侧 722/722 一致。两个试点的四条演示逐步对照，抽屉均第 128 步成功，碗盘第 77 步成功或第 90 步结束仍失败，对照中状态、控制和摄像帧的最大差均为 0。缺 Euler 的入口仍在初始化时明确失败，确认物理步数为 0。

```bash
"$C" -m stage2.replay candidate "$S/goal" --output "$T/check-replay"
"$C" -m stage2.replay compare "$S/replay-reference" "$T/check-replay" \
  --output "$T/check-replay-comparison.json"
"$R/.venv/bin/python" -m stage3.verify "$R" reference
"$C" -m stage3.verify "$R" candidate
"$C" -m stage3.verify "$R" compare
```

## 资产和平台联调

外置盘 `stage3/assets/` 有两份完整布局的可移植 MJCF ZIP、9 个独立模型包、40 项任务的实例和 BDDL 映射，并按内容识别 170 份不同的网格或纹理资源。两张场景包各保留原坐标、挂点、碰撞、相机和许可声明。两份包在独立目录解压并重新载入两次，9 个独立模型也逐个编译。抽屉实例检查中层关节，移动碗检查碰撞几何和判分位置同步。独立模型来源及待复核的对外分发权记录于清单。

OrcaLab 26.10.2 已安装到外置盘。首次 DataLink 登录时，系统默认 Firefox Snap 因缺少 `cap_dac_override` 退出。使用外置盘 `stage3/platform/launch-with-chrome.sh` 仅为 OrcaLab 本次启动改用 Chrome，复验已完成认证及资产同步。本地 MCP 可读场景、保存和重开布局。用一个临时组移动到 [0.1, 0.2, 0.3] 验证原生布局位置 round-trip，完成后恢复空场景。原生视口截图成功返回 1080 × 1080 RGBA。结果在 `platform/native-smoke.json` 和 `platform/orca-viewport-smoke.png`。

当前已登录账号的订阅映射为 0，当前本地接口支持添加已存在的资产与空组，未提供 MJCF 上传入口。两张 LIBERO 原生布局、Panda 等模型导入和带帧号的业务双相机仍待有访问权限的资产库导入入口或可离线加载的松应资产包。在平台导入并复开之前，材料标记为待导入。平台布局文件引用本地已有资产，资产可用性需要和布局分别验证。[OrcaLab 布局保存与加载](https://github.com/openverse-orca/OrcaDocs/blob/main/en/FAQ-list/068-how-to-save-and-load-custom-layouts.md)

## 相机准备

[帧协议](frames.py) 校验 world、复位轮次、实际物理子步、序列、时钟、相机名及 RGB 格式。已用固定姿态和移动腕部样例验证 EGL 图像上下方向与两机位，实测拒绝缺帧、重复、错误子步、上一轮残帧、错世界及不合规像素格式。外置盘 `render-calibration/` 保存两任务各 4 份固定状态、家具位姿、相机外参、双路 256 × 256 RGB 和本体观测。拿到可对应帧的 Orca 输出后，用同一状态比较原相机与 Orca 渲染，`--policy` 可测首个动作变化。

```bash
"$C" -m stage3.verify "$R" frames
task=put_the_bowl_on_the_plate
"$C" -m stage3.compare_images "$R" "$task" \
  "$T/render-calibration/$task.npz" "$T/render-calibration/self-comparison.json"
```

固定动作换物理和物理、渲染同时替换两项对照均需对应的松应运行端。这里保存固定状态及输入，用于后续单独改变渲染或物理时定位差异。


## 四套件全量闭环结果

| 套件 | 第二阶段 CPU | 第三阶段首次重跑 | 每项试次 |
|---|---:|---:|---:|
| Spatial | 11/20 | 11/20 | 2 |
| Object | 5/20 | 5/20 | 2 |
| Goal | 11/20 | 11/20 | 2 |
| LIBERO-10 | 7/20 | 6/20 | 2 |
| 合计 | 34/80 | 33/80 | |

首次重跑的 79/80 条结局一致，所有稳定步状态差为 0。62/80 条的状态、动作、输入帧哈希和判分全程相同。其余差异由输入帧哈希先分歧，个别用例随后出现动作与轨迹差异。双摩卡壶任务种子 1 首次重跑超时。单独闭环复跑在第 588 步成功，与原基线相同。用第二阶段冻结动作顺序单独回放，同样在第 588 步成功，全轨迹状态和判分一致，带相机回放中仍有 6 帧的输入哈希变化。首次重跑分数保留，单独复跑只用于定位。现有证据将波动定位到视觉输入与策略的交互，具体像素差异来源仍需抓取同一场景的逐帧原图。

两张试点还用新统一入口分别跑原生与候选。开中层抽屉均在第 148 步成功，碗放到盘上均在第 76 步成功。这些是冻结策略结果。上述四条演示的 128／77／90 步来自固定动作回放。

完整结果按原始运行保存在 `stage3/cpu-regression.json`、`cpu-seed{0,1}/`。单独重跑和固定动作对照分别存放在 `moka-serial-repeat/` 与 `moka-fixed-actions.json`。

### 本地 USD 导入补验

在已认证的 OrcaLab 26.10.2 中，通过随包的运行时 USD 导入服务，把原 LIBERO 黑碗的视觉三角网格导入本地专用命名空间。服务返回本地 spawnable 的资产 ID，编辑服务也能枚举该路径，因此这条通路可在没有云端资产订阅的情况下工作。用无扩展名的资产路径生成实例后，逐级查到引擎实体 `BlackBowl/visual_0`，把实例移到 `[0, 0, 0.8]` 并保存了布局。旧进程虽然能生成引擎实体，重开布局时却提示本地资产不存在。关闭旧进程并启动新进程，等编辑器日志确认已登记运行时资产，再通过 MCP 重开布局，核对了实例变换和真实网格子实体。命令行在启动时直接指定布局仍会早于资产注册并跳过模型，应在资产加载完成后重开。证据在外置盘 `stage3/platform/bowl-visual-import.json`、`bowl-visual-runtime-clean-layout.json`、`bowl-visual-roundtrip.json` 和 `startup-local-bowl-reopen.log`。

首次尝试出现了工具返回添加成功、引擎日志却报告 spawnable 无法找到的情况。验收以引擎实体树和布局重开为准。当前黑碗探针只有视觉网格和测试颜色。源纹理、碰撞、关节家具和 Panda 尚未通过这条路线验收，也尚未形成两张原任务布局。

### 九资产原生布局补验

将 Panda、三层柜、桌、炉具、黑碗、盘、奶油奶酪、瓶和架转换为本地 USD 后，经 OrcaLab 26.10.2 导入器全部生成了可查的 spawnable。导入产品内检查到 155 个碰撞组件，黑碗占 40 个。柜中层抽屉的 native joint 为 slide，轴向 [0, 1, 0]，范围约 [-0.16, 0.01] 米。Panda 的 9 个关节组件可从预制件查到。源柜中层的阻尼为 50，当前导入产品的对应阻尼为 0，接触材质和驱动器也需逐项核对。

使用官方初态索引 0 读取两项任务中 9 个实例的世界变换。两场景分别在 OrcaLab 保存、切回空场景、重开；每张布局均查到 9 个真实引擎实体子树，实体位置通过米制坐标对照。两张布局的中层柜实体 ID 不同。在临时打开的抽屉布局里，通过平台编辑接口把中层关节的初始值写为 -0.145 米，读回约 -0.145 米，上层和下层仍为 0。此项是编辑器属性读写验证，尚未验证仿真中的实际滑动。证据在 `cabinet-middle-independent.json`。截图是原生编辑视口，用于观察资产外观。当前布局保留资产级变换，Panda 官方关节初态、完整材质及场景背景、碰撞遮罩和双路 benchmark 相机仍待补齐。实际截图可见碰撞网格与视觉网格叠绘，现阶段不能用视口图替代策略观测。

外置盘 `stage3/platform/` 的 `*-native-layout.json`、`*-native-layout.evidence.json` 与同名 PNG 保存了两张布局的证据。对应的两路相机原始外参、视场角和腕部挂点在 `*-actors.json`。`local-asset-audit.json` 记录预制件碰撞数量、关节配置和哈希。`textured-import/` 保存第二版导入结果，9 个资产均已通过导入，其中网格纹理另生成了 10 个原生纹理产物。这一版本尚未用于两张布局的视觉回归，使用箱体几何的桌面材质仍缺对应 UV。

[USD 构建](export_usd.py) 使用 OpenUSD 与 Pillow 在离线构建环节产生 USD 和纹理。导入、取官方实例变换和布局复验分别由 [OrcaLab 导入](orcalab_import.py)、[布局输入](orcalab_layout_inputs.py)、[布局复验](orcalab_layout.py) 执行。导入客户端须先刷新或重启并等待运行时资产注册，再构建布局。[OpenUSD 物理属性约定](https://openusd.org/release/api/usd_physics_page_front.html)

### 官方关节初态与原生双相机联调

两张种子 0 试点布局均由 OrcaLab 写入官方初态里的 13 个有名关节。转动关节按平台编辑字段使用角度，滑动关节使用米。每张布局重开后，13 个 `initQpos`、阻尼、臂杆惯量及摩擦损耗全部通过读回。旧的未校正预制件里柜体阻尼为 0，已通过布局覆盖写回 50；抽屉原生生成的 MJCF 也带此值。证据为外置盘 `platform/*-seed0-native-layout.evidence.json` 和 `platform/native-camera-probe/runtime-generated.xml`。生成模型仍有 5 个自由体，维数与 LIBERO 原模型不同，编辑器字段一致不能证明整个动力学状态已等价。

两个原生相机 prefab 可以在同一布局注册，并分别建立 256 × 256 的 H.264 流。第一次 PNG 试验里两个相机的显示名相同，两个姿态都返回，但文件名冲突后只留下一个 PNG。独立端口试验拿到两路可解码的 RGB 流。第二次测试里两路共享 4 个相同的原始 8 字节帧头，帧头值与下发的物理索引 1201、1202、1203 均不同。现有证据支持同渲染时间的配对，尚未证明指定物理子步的配对。相机仍分别采用参考世界位姿，腕部尚未随运动更新挂点。记录在 `platform/native-indexed-camera-probe/` 与 `platform/native-indexed-camera-retry/`。[OrcaGym 相机文档](https://openverse-orca.github.io/OrcaGym/en/tutorial/sensing/rgbd-camera/)

用两种原生相机 prefab 区分桌面和腕部视角，并为两者分别设置 LIBERO 的垂直视场角及 256 × 256 RGB。流探针保留每包原始帧头，解码后按帧头对应两路图像，原始 H.264、配对的 RGB NumPy 文件、FOV 设置和头部记录在 `platform/native-two-camera-roles/`。两个视角采用固定参考位姿，配对键为渲染时间戳。现有 26 对图像的尺寸、通道和 dtype 已检查，仿真索引 1201、1202、1203 未见回传。

### 腕部动态挂载与校准

试点使用 OrcaLab 的本地 native editor 服务，把腕部相机实际挂在 Panda 的 `robot0_link7` 实体。调关节 6 增加 0.25 弧度后，腕部图像改变，相机平移约 40.85 毫米、旋转约 14.32°；桌面相机位姿保持不变。未校准时腕机与 LIBERO 参考相差约 37.54 毫米。用初始姿态求安装外参的固定修正，再用不同的关节 7 减少 0.2 弧度做验证，初始及运动后的位置误差均低于 0.1 微米，角度误差均低于 0.00001°。运动后腕部图像文件哈希改变，桌面相机的图像文件哈希相同。结果见外置盘 `platform/native-wrist-attached/wrist-motion.json` 和 `platform/native-wrist-calibrated/wrist-motion.json`。

上述结果适用于当前本地试点的模型版本、任务和两组探针动作。编辑器在直接重开带内置相机的布局时会跳过未登记的相机 prefab。复验入口先打开资产布局，再通过原生编辑服务添加相机和恢复腕部挂点。未观察到 WebSocket 帧头回传指定物理步编号，运动探针使用保持姿态后的原生 PNG 与位姿读取，因此独立的物理子步同步仍待验。

### 冻结策略对原生相机帧的响应

在挂载并校准腕机之后，原生捕获两组双路 256 × 256 PNG，分别对应官方关节初态和关节 7 扰动后的保持姿态。桌面相机使用 45°、腕部使用 75° 的垂直视场角。平台运行进程返回的 13 个有名关节值在初态与参考的最大误差为 1.12 × 10⁻⁷（转动关节用弧度、滑动关节用米）。取同一参考本体状态、任务语言及种子，只替换策略 RGB 输入。冻结 SmolVLA 第一动作向量的最大分量差为 0.3121 和 0.1607。双相机每像素 RGB 平均绝对差约 51.7–59.1（0–255）。差异汇集了当前平台环境、可见碰撞、材质、光照和渲染器的效果。本次已验证有名关节和腕部位姿，未证明两侧所有自由物体和接触状态完全一致。证据见 `platform/native-wrist-policy-input/first-action-comparison.json`；原生 PNG 及实际相机参数同目录可查。

### 原生接触、关节扫查和相机光轴复核

在“碗放盘上”原生场景中，取得 40 个碗碰撞体和 10 个盘碰撞体与 LIBERO 源名称的绑定。将同一黑碗施加 36 组位置输入，覆盖原始位置、盘心高度扫查及侧向偏移。每组在原生端读取实际碗位置、碰撞体位置和接触对，再调用同一套 LIBERO 判分逻辑。36 组接触有无和任务真假均与 CPU 参考一致。对中层抽屉做 6 个位置点的阈值扫查，两侧判分全部一致，抽屉位移与参考一致，上下层的广义坐标始终不变。证据分别在 `platform/native-bowl-optical-contact/contact-paired.json` 和 `platform/native-drawer-contact/contact-paired.json`。

光轴复核发现，直接复制 LIBERO 四元数得到的原生桌面帧取向错误，拍到的是天空。已按原生 +Y 前向、+Z 上向以及 LIBERO −Z 前向、+Y 上向作基坐标转换，并用原生 RGB 照片确认桌面和黑碗入镜。碗从初始位置移到盘上时，预计像素中心从约 (125.3, 135.2) 移到 (124.6, 171.5)，盘中心仍为 (124.7, 172.0)。对应两张 RGB 图片有 3576 个像素的单通道最大差超过 12，并可看到碗移入盘中。对象颜色输出为单色，无法据此量化遮挡或区分实例。先前的 0.3121／0.1607 首动作差是光轴错误的诊断记录；同样状态与策略输入下重抓对应相机后，首动作最大分量差为 **0.0751／0.0834**，见 `platform/native-wrist-optical-policy/first-action-comparison.json`。背景、材质及碰撞网格显示仍有差异。 [原生引擎坐标说明](https://docs.o3de.org/docs/user-guide/assets/scene-settings/scene-format-support/)

[覆盖清单生成器](native_coverage.py) 汇总四套件 40 个任务的 341 个实例引用与 170 个去重资源。两张试点布局共 18 个实例已重开核对；其余任务按实例列出候选资产和未验证的精确绑定状态，授权复核单列。外置盘证据为 `platform/native-coverage.json`。当前的原生接触扫查不代表各任务的整场物理参数、每一步图像或 80 个原生闭环已经对齐。

### 指定物理子步的抓帧复现案例

用已校准的抽屉布局和运动挂载的腕机，先后下发 `simulate_index` 4101–4105，仿真时间随请求每次增加 0.002 秒，腕关节在两个值之间交替。早期两轮都只发送了一次，因为探针未把 `--retransmit` 传入实际发送函数。修正后，每个状态实际发送 12 次，双路各收到 60 条消息，共解码 60 对图像，其中 46 对落在全部 5 个状态的稳定时间窗内。帧头与本机墙钟纳秒时间对应，送入的 5 个物理步编号在两路原始流均未回传。时间窗关联仅用于诊断。外置盘 `platform/native-snapshot-witness-qualified/held-state/held-state-streams.json` 保存发送次数、请求时间、原始帧头与解码结果。

### 无 SDK 的原生双相机快照核对

[快照探针](orcalab_snapshot_witness.py) 在抽屉试点的临时布局中加两个可移动标记，分别落在两路相机的扩展画幅边沿。每步把机器人和物体的关节位置、两个标记的位置放进同一次 `UpdateLocalEnv`。从两个 384 × 384 原始 PNG 中分别核对预期标记，再记录实际外参、图像哈希和提交的关节数组。用相同关节位置的不同标记检查换帧，再交换真实捕获的单路旧 PNG 检查拒收。重启场景后复用步号 6300–6303，换用边沿另一组位置并逐路注入上一次运行的原始图片。

两次运行共通过 8 组快照和 16 张原始 PNG。将单路替换为同一运行的旧帧，8/8 拒收。重启后在相同步号下注入上一轮的单路帧，8/8 拒收。抓取一组约 0.62–0.64 秒，包含探针主动等待的 0.5 秒。两次运行的原图、关节数组和拒收记录分别存于外置盘的 `platform/native-snapshot-witness-qualified/snapshot-witness/` 和 `platform/native-snapshot-witness-qualified-reset/snapshot-witness/`。

扩大垂直视场角后，中心 256 × 256 的针孔投影保持原焦距。中心裁切与原生直接输出 256 × 256 的 RGB 平均绝对差为 1.75–2.58（0–255）。加入标记后，中心裁切相对同一扩展画幅无标记对照的平均绝对差为 0.21–0.29。该方案用于核对离线送入 OrcaLab 的快照。当前 LIBERO 正式策略输入沿用原评测配置。原生闭环仍需松应提供无标记、同世界同物理子步的双路 RGB，以及复位代次和实际完成的物理步身份。官方公开协议把 `simulate_index` 放在状态更新请求里，PNG 响应只有机位与位姿。本机运行的旧帧序号和时间查询 RPC 均返回 `UNIMPLEMENTED`，记录在 `platform/native-frame-rpc-capabilities.json`。[26.10.2 公开协议](https://github.com/openverse-orca/OrcaGym/blob/v26.10.2.1/orca_gym/protos/mjc_message.proto) · [26.11.1.6 公开协议](https://github.com/openverse-orca/OrcaGym/blob/v26.11.1.6/orca_gym/protos/mjc_message.proto) · [官方相机文档](https://openverse-orca.github.io/OrcaGym/en/tutorial/sensing/rgbd-camera/)

```bash
export PYTHONPATH="$T/camera-probe-deps:$T/usd-build-deps"
calibration="$T/platform/native-guide-wrist-calibration/wrist-motion.json"
first="$T/platform/native-snapshot-witness-qualified"
repeat="$T/platform/native-snapshot-witness-qualified-reset"
"$C" -m stage3.orcalab_wrist_probe "$R" "$T/platform/guide-camera-input.json" \
  "$T/platform" "$T/orcalab/bin/orcalab-cli" "$first" --calibration "$calibration" \
  --check-streams --retransmit --witness
"$C" -m stage3.orcalab_wrist_probe "$R" "$T/platform/guide-camera-input.json" \
  "$T/platform" "$T/orcalab/bin/orcalab-cli" "$repeat" --calibration "$calibration" \
  --witness --witness-reset-from "$first/snapshot-witness"
"$C" -m stage3.audit_delivery "$R" --require-camera-witness
```

### 独立示范索引、跨任务复位和碰撞可视化

四条示范已独立登记在 `stage3/demonstrations.json`。用 `stage3.inputs --demonstrations` 对照外置盘原始 HDF5，逐一确认导出的起始状态与动作数组完全一致，并记录对应 XML 和参考回放哈希。80 条评测的官方初态继续由 `trials.json` 索引。跨任务复位检查每次重建环境并做初态 0→1→0，之后去另一个任务再回原任务，逐条核对完整状态、相机方向和首帧，记录在 `frames-and-layouts.json` 的 `cross_task_reset`。

黑碗的碰撞可见性另做了原生 A/B 采样。带源纹理的普通导入和给碰撞网格设置 USD 透明材质的导入都保留了 40 个原生碰撞体。单独摆放、固定相机和光照后，透明材质版本依旧能看到碰撞网格叠绘。未采用这项变更作为正式资产。两份模型和对照图可在 `platform/bowl-material-verification/` 复核。平台需要能独立设置的渲染可见性与碰撞开关。

### 碰撞隐藏版与可复用试点包

新版导出把碰撞形状标记为 USD `guide`，并启用 OrcaLab 运行时导入的 `filter_guide_purpose`。平台生成的 9 个预制件共保留 155 个 `EditorMjGeomComponent`，原先附在碰撞形状上的渲染网格数量降为 0。黑碗仍有 40 个碰撞体，视觉只用 1 个网格。源场景里同时参与可视与碰撞的几何分别输出视觉和碰撞版本，避免把炉具底座一并隐藏。[OpenUSD 物理属性约定](https://openusd.org/release/api/usd_physics_page_front.html)

在新启动的 OrcaLab 进程中，由运行时资产完成注册后，分别重开两套种子 0 布局。每套 9 个实例、13 个关节的初态及物理参数均复验；碗盘的 36 个接触/判分样本和抽屉 6 个判分样本仍与参考一致。新版证据见外置盘 `stage3/platform/guide-assets-prefab-audit.json`、`*-seed0-guide-native-layout.fresh-process.json`、`native-bowl-guide-contact/` 及 `native-drawer-guide-contact/`。Panda 固定子部件随最近的动力学连杆挂载，原来分离的视觉和碰撞实体都纳入对应连杆坐标系。

可复用本地包为外置盘 `stage3/assets/libero-orcalab-seed0-pilots.zip`，内含 9 份可重导入的 USD 及对应贴图、两张布局、相机标定输入、原生验证资料和来源须知，共 43 个逐文件校验的条目。导入时使用 OrcaLab 26.10.2、本地命名空间前缀 `libero_stage3_guide` 和 guide 过滤，等导入资产注册完成后再打开布局。内置相机需要从验证脚本重新登记，当前桌面用的原始立方体贴图也还需补齐。包在本地验证，素材再分发权待来源确认。


碰撞隐藏版用同一冻结策略和两组采样姿态再次比对视觉输入，首动作最大分量差为 0.04126／0.04135。RGB 平均差仍达 74.9–86.4；这轮也更新了纹理和 Panda 部件的挂载，动作结果不能归因于单一变化。证据见 `platform/native-guide-wrist-policy/first-action-comparison.json`。原版 MJCF/OBJ 无需依赖缺失的历史 MTL 才能生成 Panda 外观：本批 50 个 OBJ 的历史 MTL 引用均缺少原 MTL，构建使用入口编译后的材质颜色。另对 50 个碗盘碰撞体进行字段对照，几何扫查均通过，但摩擦、`solref`、`solimp` 仍与源值不同。明细在 `platform/guide-assets-source-field-audit.json`。


### 原生接触参数写回和运行时校验

在隐藏碰撞网格的两张试点布局中，对照源 MJCF 写回所有 155 个碰撞体的摩擦、求解参考值、阻抗分量、接触维度、边距和优先级。对 310 个场景实例的属性逐一保存、重开并读回，然后直接读取 OrcaLab 启动仿真后生成的 MJCF，逐个对照有效字段。两张场景各 155 个碰撞体全量绑定并匹配；源 `solimp` 最后两项都是默认 0.5、2.0，按生成模型生效的默认值计入对照。42 组碗盘接触与抽屉判分在新版布局上仍全部一致。旧版导入的 50 项碗盘接触字段差异仅保留作诊断。

外置盘 `platform/contact-fields-runtime-*/field-parity.json` 是运行时对照，`contact-paired.json` 是谓词回归，`*-guide-native-layout-contact.evidence.json` 保留编辑器写入和读回。试点 ZIP 已更新，优先使用两张 `layouts/*-contact.json`。更新后的 `platform/native-coverage.json` 逐任务列出待绑定实例、对象、碰撞体、区域、相机、待验参数及素材授权状态。当前接触审计未覆盖原版背景与光照整套视觉一致性、指定物理步取帧及 Euler 原生部署。

### 深度遮挡和第三章交付核查

以同一碗盘姿态分别捕获原版和 OrcaLab 的深度。OrcaLab 26.10.2 的 NPY 标记为大端 float32，但三个正对桌面的已知距离 0.525、0.875、1.225 米均表明，当前输出需要按字节索引 [1, 0, 3, 2] 重排后再按大端解码，最大误差约 3.6 × 10⁻⁸ 米。保留原始 NPY；转换仅用于本次验证的格式和版本。

对照时用参考环境的分割图定位从盘面变为碗的 804 个像素。OrcaLab 有 495 个对应像素的可见深度缩短超过 1 毫米，中位缩短量约为 9.17 毫米；参考中位值约为 22.74 毫米。参考中始终可见的盘面像素有 607 个，OrcaLab 有 142 个像素的深度缩短超过 1 毫米，中位变化为 0。结果支持碗移动后遮挡盘面，并量化当前两套资产和渲染的轮廓差异。该方法以参考掩码定位区域，原生实例分割仍不可用。原始快照与结果在 `platform/native-bowl-occlusion/`，标定原始文件在 `platform/native-depth-calibration-verified/`。用 [深度标定](orcalab_depth_calibrate.py) 和 [遮挡对照](compare_native_depth.py) 可复验。

| 第三章要求 | 交付与验证 |
|---|---|
| 冻结入口和输入 | 四套件 80 条配置及 160 条已归档轨迹通过身份和哈希复核。4 条 HDF5 示范单列。统一入口用同一冻结策略跑通两个试点。 |
| CPU 宿主接口隔离 | 状态、控制、判分和相机均由独立接口注入；两任务跨任务复位、四条示范、四组轴向控制及 722 个判分状态对应存证。80 条新闭环与基线逐条比对，首次 33/80 与基线 34/80 的一条波动已用单独复跑及固定动作复现定位到首帧视觉输入。 |
| 本地资产与任务映射 | 9 个 USD 资产、两张 OrcaLab 样板、155 个碰撞体/场景、40 项原场景映射和待导入/待授权字段齐备。两张样板均在新进程重开核对，新版接触字段由原生 MJCF 校验。 |
| 渲染与故障准备 | 双相机静态帧、腕机真实挂载与运动、投影和遮挡对照以及冻结策略首动作差已实测。平台当前无法回传指定物理步编号，已执行第三章的时序校验回退方案，完成 8 类坏帧注入与两种原生抓帧复现。 |

使用 `python -m stage3.audit_delivery "$R"` 复核文件清单、示范与评测身份、判分及原生试点证据和受测限制，结果写入外置盘 `stage3/delivery-audit.json`。现有工作范围为第三章。物理步编号回传、Euler SDK/原生依赖替换、以及素材公开发布权分别需要平台交付或授权，相关复验留到具备条件时。
