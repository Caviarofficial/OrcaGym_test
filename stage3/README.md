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

## 第三章第 5–7 项补验

外置盘 `stage3/platform/chapter3-probes` 保存了两张试点布局的控制 RPC、CPU 初态和计时证据，以及抽屉试点的无标记原始 PNG。

- **单世界步进。** 两试点均按官方初态 0→1→0 重建 CPU 候选。六组结果都观察到单步 0.002 秒、每次策略动作 25 子步和 0.05 秒。读取保持状态时未推进时间。OrcaLab 服务在两张导入布局均报告默认步长 0.001 秒，`MJ_Step` 返回空回执；报告将服务端完成步数和时钟留空。
- **控制与判分。** 两场景 RPC 返回 43 个速度自由度、43×43 质量矩阵和 43 维偏置力，两种接触接口也均有返回。当前布局返回零执行器和零 site，空控制写入成功仅说明接口可调用。Panda OSC 仍需要恢复末端参考点及力矩／夹爪通路，再做逐轴与示范对照。
- **原始双相机。** 连续发送 8 次无标记 PNG 请求，每次等两个文件后才发下一次，共收到 16 张 256×256 图像。两轮均出现相机关节请求已改变而腕机回传位姿沿用上一请求的情况。在重复姿态及复用编号时，PNG 接口仍无实际物理步身份。此处两轮为客户端编号代次，用于复测请求，服务端重启后的旧帧验证沿用前文已有标记证据。正式评测仍需可验证的渲染完成信号。

```bash
export PYTHONPATH="$T/camera-probe-deps:$T/usd-build-deps"
"$C" -m stage3.orcalab_control_probe "$R" "$T/platform" "$T/orcalab/bin/orcalab-cli" \
  "$T/platform/chapter3-probes"
"$C" -m stage3.orcalab_wrist_probe "$R" "$T/platform/guide-camera-input.json" \
  "$T/platform" "$T/orcalab/bin/orcalab-cli" "$T/platform/chapter3-probes/wrist" \
  --calibration "$T/platform/native-guide-wrist-calibration/wrist-motion.json" --serial-frames
```

### 从 OrcaLab 导出模型恢复控制接口

用 `LoadLocalEnv` 和 `LoadContentFile` 从两个实际运行布局导出 MJCF 与引用网格。在离线副本中，按有名关节补入源模型的 7 个力矩执行器和 2 个夹爪执行器，并从源模型求出抓取 site 相对 Panda link7 的变换。两份模型分别完成零动作、七维正负单轴，共 15 个控制周期，每周期 25 子步、0.05 秒。末端 Jacobian 的有限差分最大误差分别为 2.28×10⁻¹⁰ 和 2.87×10⁻¹⁰。结果保存在 `platform/chapter3-probes/model-recovery`。本次控制执行在离线 MuJoCo 副本，在线 OrcaLab 资产的执行器与 site 仍待绑定。

无标记相机复验在状态提交和 PNG 请求之间等待 250 毫秒。相比立即抓帧，同样 8 次请求的腕机位姿按预期交替，16 张原始图像已保存在 `platform/chapter3-probes/wrist-settled/serial-frames`。固定等待改善了本次观测时序，紧随发回的位姿不能单独证明两张图像来自同一已完成的物理子步。

在前述控制探针命令末尾加 `--offline-controls`，输出目录使用 `"$T/platform/chapter3-probes/model-recovery"`。在腕机探针命令末尾加 `--serial-settle .25`，输出目录使用 `"$T/platform/chapter3-probes/wrist-settled"`。

### 四条示范回放和无标记原始帧故障注入

恢复模型按名称移植原始示范初态，并用与候选环境一致的 25 子步 OSC 时序重放四条动作序列。抽屉两条均完成 128 个控制步，碗盘两条分别完成 90 和 77 步。四条在第 1 个控制步出现位姿、关节状态和控制量差异，原参考成功的三条在对应终点没有触发成功谓词。初态下 Panda 七轴质量矩阵最大元素差为 0.546–0.549，偏置力最大分量差为 7.70–7.89。这说明恢复 site 与执行器后还需核对导入模型的动力学。差异明细位于外置盘 `platform/chapter3-probes/recovered-demo-replay`，评测口径仍使用原参考环境。

把立即抓帧和等待 250 毫秒两次实机 PNG 的哈希逐张核对后，用这些图像注入迟到、提前、同姿态前一步、复用步号、其他抓取会话、缺帧、重复和截断等故障，共 56 次均被校验器拒收，4 对交换到达顺序的有效样本通过。此处身份由测试端注入，以验证校验器；正式原生抓帧仍须取得渲染端步号或可验证的完成信号。结果在 `platform/chapter3-probes/unmarked-frame-faults.json`。

```bash
probes="$T/platform/chapter3-probes"
"$C" -m stage3.orcalab_recovered_replay "$R" "$probes/model-recovery" "$probes/recovered-demo-replay"
"$C" -m stage3.orcalab_serial_frames "$probes/wrist/serial-frames" \
  "$probes/wrist-settled/serial-frames" "$probes/unmarked-frame-faults.json"
```

对照模型显示导入后的 link7 保留了原连杆 0.5 kg 的质量，而原模型焊接在 link7 上的手部与夹爪壳体合计另有 0.8 kg。用平行轴定理恢复整组刚体的质量、质心和惯量后，离线重跑四条示范，初态七轴质量矩阵最大元素差降到 0.188–0.195，偏置力最大分量差降到 4.18–4.27。示范结局仍与未修复版相同。复跑时给 `orcalab_recovered_replay` 加 `--restore-wrist-inertia`，输出目录改为 `"$probes/recovered-demo-wrist-inertia"`。

### 焊接子刚体惯量与原生重导入

USD 导出现在把无独立关节的子体质量、质心和惯量合并到最近的动力学连杆。用新命名空间重导入 Panda，在新启动的 OrcaLab 中替换两张试点布局的机器人。两张布局生成的 MJCF 均读回 link7 为 1.3 kg、两个手指各为 0.11 kg，抽屉与碗盘的 42 组接触和判分复测全部一致。原布局保留。替换后的模型用离线 OSC 重跑四条示范，初态质量矩阵最大元素差为 0.164–0.171，偏置力最大分量差为 4.10–4.18，三条参考成功仍未复现。

另在原导入模型的离线副本中，以各示范的相同初态做坐标系对照。将源惯性中心和主轴转换到导入连杆坐标系，并修正末端 site 方向，初态质量矩阵最大元素差降至 2.90–3.53 × 10⁻⁶，偏置力最大分量差降至 3.92 × 10⁻⁶–1.10 × 10⁻⁵。此结果验证初态坐标系错配是动力学偏差的重要来源。运行中首个控制周期仍有差异，示范成功结局尚未对齐。

图形界面启动的 26.10.2 已完成无标记 PNG 抓帧。去掉 `DISPLAY` 和 `WAYLAND_DISPLAY`、以 `QT_QPA_PLATFORM=offscreen` 在独立工作目录做有界启动探测，未观察到引擎就绪或图像输出。该探测与图形实例共用主机，单独部署仍需验证。日志在外置盘 `platform/chapter3-probes/headless`。

原生重导入、运行时 MJCF、控制和接触复测位于 `platform/chapter3-probes/inertia-asset`。初态坐标系试验使用 `orcalab_recovered_replay --align-inertial-frames`，结果位于 `platform/chapter3-probes/recovered-demo-aligned-inertia`。

### 两套原生布局按官方种子复位、80 条覆盖回填

对抽屉和碗盘各保存三份独立布局，按官方初态 0→1→0 重开场景和仿真服务。每轮用对应试次的固定家具位姿更新布局，再通过公开 RPC 绑定并恢复 17 个源关节。六轮的关节位置、速度以及四个自由物件的位置和朝向读回误差均为 0。桌、柜、炉、酒架各取一个实际碰撞体，换算回各自 Actor 局部坐标；seed 0 与 seed 1 的最大差约 1.01×10⁻⁸ m。服务可将默认步长 0.001 秒设为并读回 0.002 秒。仿真时钟和实际完成子步的回执仍缺，Panda 末端 site 查询为空，按名写入力矩执行器未被接受，因此这些证据用于签收坐标和布局复位，整套原生闭环单独标记待验。

`coverage.json` 逐行汇总四套件 40 项、每项 2 种子，对照官方初态重跑了 80 次 CPU 复位，关联 80 条现有 CPU 闭环，并登记了两个试点、四条试次的原生坐标和碰撞体核对。其余条目保留源资产映射及待验证的实例。原始证据位于外置盘 `stage3/platform/chapter3-probes/fixture-restores-verified`。

```bash
probes="$T/platform/chapter3-probes"
"$C" -m stage3.orcalab_control_probe "$R" "$T/platform" "$T/orcalab/bin/orcalab-cli" \
  "$probes/fixture-restores-verified" --separate-fixture-layouts \
  --panda-asset assets/_runtime/libero_stage3_inertia_panda/panda
"$C" -m stage3.chapter3_coverage "$R" "$probes/coverage.json"
```

### 虚拟显示器抓帧和夹爪几何对照

在 Linux 上将 Ubuntu 的 Xvfb 包解压到外置盘，使用私有 Xauthority 和禁用 TCP 的虚拟显示器 `:92`，以 Qt xcb 启动 OrcaLab。应用进程的 `DISPLAY` 确认为 `:92`，没有 Wayland 显示变量。用同一抽屉试点、同一腕机标定，完成 8 次双路抓帧，读取 16 张有效的 256×256 RGB。腕机回传位置按预期交替；用这批实际 PNG 再做身份和像素故障注入，56 次全部拒收。此方式依赖虚拟 X11，且帧仍缺引擎返回的物理步身份。软件包校验、启动日志、PNG 与报告均在 `platform/chapter3-probes/headless/xvfb`。

夹爪复测发现，导入模型两侧的指垫尺寸与参考一致，初态中心各偏移约 20.83 mm，其中沿滑轴和垂直滑轴的分量各约 14.7 mm。以共享世界关节坐标系分别求 USD 两端的局部旋转，重导入后，指垫误差和四条示范结局均未改善。证据在 `platform/chapter3-probes/shared-joint-frame`。另在离线对照中校正手指原点与惯性坐标，成功复现一条抽屉和一条碗盘示范的成功结局；另一条抽屉仍失败，原本失败的碗盘第 0 条变为在第 68 步误成功。该修正仅用于诊断，不能作为正式物理资产验收。明细在 `platform/chapter3-probes/recovered-demo-aligned-fingers`。

```bash
# 停止占用该编辑工作区的 OrcaLab 后，在虚拟 X11 进程就绪时启动。
virtual="$T/platform/chapter3-probes/headless/xvfb"
env -u WAYLAND_DISPLAY DISPLAY=:92 XAUTHORITY="$(cat "$virtual/authority-path")" \
  QT_QPA_PLATFORM=xcb "$T/platform/launch-with-chrome.sh"
# 另开终端，复用前述腕机探针，输出放到 "$virtual/virtual-display-capture"。
```

虚拟显示器下又复跑了 8 次双路抓帧。每次先暂停服务，写入关节位置和零速度并执行前向计算，分别在抓帧前后读取运行时状态。8 次的运行时位置与速度在取帧期间逐项保持一致，16 张原图均已校验。对应证据在 `platform/chapter3-probes/headless/xvfb/held-runtime`。冻结读回证明采集窗口中的状态保持，不足以证明渲染队列消费的是这个物理子步。

### OrcaLab 在线末端查询与 Panda 执行器

运行时 USD 导入器支持从 MuJoCo USD 定义生成执行器。用 `export_usd --mjc-controls` 为 Panda 写入九个 `MjcActuator` 和 MuJoCo 场景定义，重新导入专用资产。两张 OrcaLab 布局均实际枚举了九个执行器，七个力矩通道的增益和限幅、两个夹爪位置通道的增益和仿射偏置均可读回。引擎枚举顺序与原 LIBERO 顺序相反，适配器按名称建立索引后再写控制向量。插入的 site 尚未出现在 `QueryAllSites` 中，因此在线控制取 link7 的位姿与固定局部变换，调用公开 `MJ_Jac` 得到末端点的 Jacobian。两场景各做了 14 组正负关节扰动，末端点位置最大误差低于 1.5×10⁻⁸ m，姿态最大误差低于 3.9×10⁻⁸ rad，在线 Jacobian 与有限差分的最大偏差均低于 7.6×10⁻¹⁰。此项解决了在线末端读回，但采样时钟仍需引擎确认。 [MuJoCo USD 执行器定义](https://github.com/google-deepmind/mujoco/blob/main/src/experimental/usd/mjcPhysics/schema.usda)

新增在线 OSC 探针以 25 次单步请求执行一次策略动作，各子步读回关节状态、实际执行器力和命名状态。零动作保持时 Panda 手臂变化低于 1.1×10⁻⁹ rad，服务中编辑器辅助刚体仍会移动，因此运动检查只统计 Panda 的命名关节。原始结果位于外置盘 `platform/chapter3-probes/virtual-site` 与 `platform/chapter3-probes/mjc-controls`。

```bash
probes="$T/platform/chapter3-probes"
"$C" -m stage3.orcalab_control_probe "$R" "$T/platform" "$T/orcalab/bin/orcalab-cli" \
  "$probes/mjc-controls/native-demos-verified" --native-osc --native-demos \
  --panda-asset assets/_runtime/libero_stage3_mjc_controls_panda/panda
```

在线 OSC 实测完成两张布局各 15 个控制周期，覆盖零动作、六轴双向扰动和夹爪开合，共记录 750 个单步请求后的力和状态回读。两侧六轴双向动作各 12 个周期均观测到 Panda 命名臂关节移动。七个臂力矩通道实际读回与写入逐步一致。在线重放四条固定动作示范也已完成。两条抽屉均跑到参考成功的第 128 步，成功谓词仍为假。碗盘负例在第 90 步保持失败，正例在参考成功的第 77 步仍为假。在线执行器和末端查询通路已可用，示范成功时序仍有差异，正式原生策略评测尚待验收。

### 修正后的指垫资产在线复验

两张试点的五档夹爪开合扫查表明，指垫的约 20.83 mm 平移偏差与开合量无关，校正向量跨布局的分量差低于 1 μm。使用测得的局部偏移更新手指的碰撞形状、视觉几何与质心，另存资产并重新导入 OrcaLab。再次扫查两场景的 20 个指垫位置，最大偏差为 1.48×10⁻⁷ m。

修正资产的在线示范结果为：抽屉第 0 条第 128 步仍失败，第 1 条第 128 步成功；碗盘第 0 条提前在第 68 步误成功，第 1 条第 75 步成功，参考为第 77 步。两条正例恢复成功，另有一条漏判和一条误判，因此按诊断变体保存。尝试进一步直接写入所有连杆的惯性坐标时，五个连杆的校准量在两个布局间超过一致性阈值，工具拒绝生成该公共资产。相关数据位于外置盘 `platform/chapter3-probes/finger-corrected` 和 `platform/chapter3-probes/frame-calibrated`。

`python -m stage3.audit_chapter3 "$probes"` 汇总阶段 5–7 的证据到 `chapter3-audit.json`，分别记录求解器、在线控制与判分结果，以及相机是否具备可验证的物理帧身份。

### 碗盘双相机的跨运行复验

`orcalab_wrist_probe --task put_the_bowl_on_the_plate` 可在碗盘布局自动配置固定相机和真实腕机挂点。Xvfb 下独立启动、停止、再重启两次仿真，复用请求编号 7300–7303，共得到 16 对、32 张无标记 256×256 RGB。每组的 OrcaLab 状态在取帧前后保持一致。用两次真实采集的图像注入跨运行、同姿态的前一步、缺帧、乱序等故障，56 次全部拒收，4 对合法乱序通过。故障身份由测试端注入，运行时图像仍缺渲染端返回的实际物理子步。证据位于 `platform/chapter3-probes/headless/xvfb/bowl-first`、`bowl-restart` 和 `bowl-restart-faults.json`。

```bash
for run in first restart; do
  "$C" -m stage3.orcalab_wrist_probe "$R" \
    "$T/platform/put_the_bowl_on_the_plate-seed0-guide-native-layout-contact.json" \
    "$T/platform" "$T/orcalab/bin/orcalab-cli" "$virtual/bowl-$run" \
    --task put_the_bowl_on_the_plate --serial-frames --serial-settle .25 \
    --calibration "$T/platform/native-guide-wrist-calibration/wrist-motion.json"
done
"$C" -m stage3.orcalab_serial_frames "$virtual/bowl-first/serial-frames" \
  "$virtual/bowl-restart/serial-frames" "$virtual/bowl-restart-faults.json"
```

### 按布局校准惯量后的在线对照

给两张试点各导入一份独立的指垫修正与连杆惯量变体，保留不同的资产 ID。在线重放四条示范，逐步记录命名关节、末端点、控制量、接触和谓词。全部在第 1 个控制步发现状态或力矩差异；碗盘负例的碗盘接触首次分歧在第 57 步，第 68 步才误触发成功。两条正例恢复成功，抽屉第 1 条在第 128 步，与参考相同，碗盘第 1 条在第 76 步，早于参考 1 步。抽屉第 0 条在第 128 步仍失败。这两份模型留作对照，完整轨迹记录在 `platform/chapter3-probes/layout-inertia`。

两张试点还分别进行了单步请求后的冻结抓帧。启动后设置并读回 0.002 秒步长，写入测试姿态、请求一次 `MJ_Step(1)`，读取步后位置和速度，再保持该状态抓取桌面与腕部原图。两任务各 8 对原图，抓帧前后读回状态逐项一致。步进回执仍为空，渲染端未回传物理子步身份。这组结果核实了「请求步进、读回、保持、抓取」链路，也保留了正式同步需要的服务端确认缺口。记录位于 `platform/chapter3-probes/headless/xvfb/stepped`；复跑时为对应任务的腕机探针加 `--serial-after-step`。

### 第 5–7 点交付核对

| 条目 | 本轮交付证据 | 正式评测边界 |
|---|---|---|
| 5. 单世界步进 | 两试点 CPU 0→1→0 共六轮，读回 0.002 秒单步及 0.05 秒控制周期，暂停读回保持状态。原生服务版本、步长设置、GPU 枚举与 Euler 导入失败另有记录。 | OrcaLab 的空步进回执无法用来签收引擎时钟。待运行包交付后复用探针实测 Euler。 |
| 6. 在线控制、状态和判分 | 两试点各 15 组 OSC 探测，750 个单步请求逐步核对力矩与状态。四条在线固定示范记录第一个状态、力矩、接触和谓词分歧。改进布局的 42 组静态接触判分对照通过。40 项、80 条覆盖已逐试次登记。 | 轨迹和成败尚未全部对齐，所有候选资产变体均保留版本和差异记录。 |
| 7. 原始双相机 | 两试点在 Xvfb 下逐请求暂停、读回状态并抓取 256×256 双路原图。保留单步后的串行抓帧、跨启动复用编号、相邻同姿态与坏帧样例。 | 采用本节预定的串行诊断交付路径，正式评测沿用已验收的相机配置，渲染端物理步身份待补验。 |

在外置盘生成最终证据索引：`"$C" -m stage3.audit_chapter3 "$probes"`。

GitHub 公开摘要见[第 5–7 点交付审计](../results/stage3/chapter3-audit.json)与[80 条试次覆盖](../results/stage3/chapter3-trial-coverage.json)。原始 PNG、模型、网格、逐步轨迹及调试日志保存在外置盘。
