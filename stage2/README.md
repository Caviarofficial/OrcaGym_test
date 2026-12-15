# LIBERO-Goal 独立运行与对照评测

第二阶段的候选环境使用 OrcaGym 的 MuJoCo 核心与随包的 Panda OSC，直接读取离线导出的场景、状态和任务绑定。相机暂用 MuJoCo 本地 EGL 渲染，评测侧按原时间点采样。原生参考环境负责离线导出资产和生成对照轨迹。评测策略在第三个 Python 环境运行，通过子进程管道接收当前观测。

## 安装和复现

下列命令从仓库根目录执行。外置盘变量指向原始数据、固定版 LIBERO 源码和阶段二产物。

```bash
R="${ORCA_RESOURCES:?请设置 ORCA_RESOURCES 为资源目录的绝对路径}"
S="$R/stage2"
REF="$R/.venv/bin/python"
CAND="$S/candidate/bin/python"

export MUJOCO_GL=egl PYTHONNOUSERSITE=1
export ORCA_LIBERO_CHECKOUT="$R/libero-source"
export ORCA_LIBERO_CACHE="$R/demo-cache"
export ORCA_LIBERO_DATASETS="$R/datasets"
export HF_HOME="$S/hf-cache"
export UV_CACHE_DIR="$R/.uv-cache"

uv pip install --python "$REF" -r requirements.txt
"$REF" prepare_runtime.py
uv venv --python "$REF" "$S/candidate"
uv pip install --python "$CAND" -r stage2/requirements-candidate.txt
uv pip check --python "$CAND"

"$REF" -m stage2.export_goal "$S/goal"
"$REF" -m stage2.replay reference "$S/goal" --output "$S/replay-reference"
"$CAND" -m stage2.replay candidate "$S/goal" --output "$S/replay-candidate"
"$CAND" -m stage2.replay compare "$S/replay-reference" "$S/replay-candidate" \
  --output "$S/replay-difference.json"
"$REF" -m stage2.check_protocol reference "$S/goal" "$S/protocol-reference"
"$CAND" -m stage2.check_protocol candidate "$S/goal" "$S/protocol-candidate"
"$CAND" -m stage2.check_protocol compare "$S/protocol-reference" "$S/protocol-difference.json" \
  --comparison "$S/protocol-candidate"
"$REF" -m stage2.check_predicates reference "$S/goal" "$S/replay-reference" "$S/predicates-reference.json"
"$CAND" -m stage2.check_predicates candidate "$S/goal" "$S/replay-reference" "$S/predicates-candidate.json"
```

参考侧的安装步骤还需要方案中固定的 LIBERO checkout 和原始两份演示。大文件本机位于 `stage2/goal`、`stage2/replay-*`、`stage2/protocol-*` 和 `stage2/smolvla`。场景清单保留文件哈希和来源许可。

## 冻结策略评测

策略选用 [BurgQ SmolVLA LIBERO 100k](https://huggingface.co/BurgQ/smolvla-libero-bs32-100k)，权重固定在修订 `238fb0654cd598e287f8b6c2d64bd09af239c76f`，SHA-256 为 `88638a6aa1399327d79418265b224b883e7af6b5a7855c3b0aa6b7929ff1f971`。使用发布方声明的 [LeRobot 提交](https://github.com/huggingface/lerobot/tree/7e241bd630a3719a56157a497ce5d08f244784f1) 和 `SmolVLM2-500M-Video-Instruct` 的本地固定快照。策略使用发布方的 256 像素输入和原预处理。环境流程按固定版 LIBERO 单环境配置执行 5 次零动作、每任务 20 个试次及最多 600 个策略步，显式使用 `use_mp=false` 的单环境口径，使用原初始状态列表的顺序。

```bash
uv venv --python 3.12 "$S/policy-release"
POL="$S/policy-release/bin/python"
uv pip install --python "$POL" \
  'lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git@7e241bd630a3719a56157a497ce5d08f244784f1' \
  'torch==2.11.0' 'transformers==5.5.4'

BACKBONE="$HF_HOME/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"
"$REF" -m stage2.evaluate reference "$S/goal" --output "$S/closed-reference" \
  --policy-python "$POL" --checkpoint "$S/smolvla" --backbone "$BACKBONE"
"$CAND" -m stage2.evaluate candidate "$S/goal" --output "$S/closed-candidate" \
  --policy-python "$POL" --checkpoint "$S/smolvla" --backbone "$BACKBONE"
"$CAND" -m stage2.paired_report "$S/closed-reference" "$S/closed-candidate" "$S/paired.json"
```

参考侧重复评测使用相同参数和新的输出目录 `closed-reference-repeat`，然后生成重复性报告并应用预设的工程门槛。

```bash
"$CAND" -m stage2.paired_report "$S/closed-reference" "$S/closed-reference-repeat" "$S/reference-repeatability.json"
"$CAND" -m stage2.paired_report "$S/closed-reference" "$S/closed-candidate" "$S/paired.json" \
  --repeatability "$S/reference-repeatability.json" --qualification "$S/qualification.json"
```

评测中断后可在原命令追加 `--resume`，续跑会校验记录的配置及已落盘轨迹。每条轨迹保留初态索引、动作、状态、成功信号、输入帧哈希和最终双相机帧。报告标明差异出现的首个索引，并逐任务汇总候选侧增减的成功试次。

## LIBERO 四套件双种子复评

本轮范围为 LIBERO-Spatial、LIBERO-Object、LIBERO-Goal 和 LIBERO-10，各 10 项。每项用官方初态索引 0、1，并分别用 0、1 初始化环境和冻结策略。每个种子分别在原生和 OrcaGym 侧闭环评测一次。此前 LIBERO-Goal 的每项 20 试次结果独立保存。

```bash
for seed in 0 1; do
  bundle="$S/standard-bundle-$seed"
  "$REF" -m stage2.export_goal "$bundle" --suite standard --seed "$seed" --trials 1
  "$REF" -m stage2.evaluate reference "$bundle" --output "$S/standard-seed$seed-reference" \
    --policy-python "$POL" --checkpoint "$S/smolvla" --backbone "$BACKBONE" \
    --trials 1 --policy-seed "$seed" --initial-offset "$seed" --resume
  "$CAND" -m stage2.evaluate candidate "$bundle" --output "$S/standard-seed$seed-candidate" \
    --policy-python "$POL" --checkpoint "$S/smolvla" --backbone "$BACKBONE" \
    --trials 1 --policy-seed "$seed" --initial-offset "$seed" --resume
  "$CAND" -m stage2.paired_report "$S/standard-seed$seed-reference" "$S/standard-seed$seed-candidate" \
    "$S/standard-seed$seed-paired.json"
done
"$CAND" -m stage2.full_report "$S/standard-bundle-1" "$S/all-protocol-difference.json" \
  "$S/standard-coverage.json" "$S/standard-seed0-paired.json" "$S/standard-seed1-paired.json"
```

实际首轮沿用 `all` 场景包中四套件的种子 0 轨迹。已有结果可从 `standard-seed0-*` 和 `standard-seed1-*` 目录读取。场景探针包含全部官方初态恢复和双相机对照，闭环计分仅汇总上述四套件的两个种子。

## D 阶段

[接入与松应交付清单](D阶段接入与松应交付清单.md) 记录 Euler 入口、依赖审计和 SDK 到位后的复跑办法。
