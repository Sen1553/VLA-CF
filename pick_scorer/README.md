# 基于冻结 π0.5 的 Pick Action Scorer

本目录接收 `build_pick_preferences.py` 的输出，实现特征导出、偏好训练、验证、断点恢复和动作梯度计算。原始 HDF5、偏好索引以及 π0.5 权重保持只读。

**梯度对齐联合训练** 见[标签构造、训练和基线对比](gradient_alignment.md)。可选的雅可比方向监督使用独立 NPZ。原有训练命令默认只优化偏好损失和分数正则项。

**Spatial10 双碗验证** 见[目标对梯度、配对回放和 π0.5 在线三组比较](spatial10_verification.md)。保留同一批初态，比较无引导、原 Full 和联合训练 Scorer。

**跨套件训练** 见[几何规则和 VLM 分阶段标注](../eval/build_vlm_preferences.md)和[整任务留出及动作消融](holdout.md)。新版索引按任务、偏好类型、正目标、阶段、轨迹、窗口逐级均衡采样。评估按任务区分同名目标。三个 suite 共用同一个评分头，训练命令指定 `--state-mode none`。

**在线闭环验证** 见 [π0.5 在线抓取引导与配对验证](../eval/online_pick_guidance.md)。使用单条指令、前 5 步 XY 单位梯度、去噪后半程引导。检测到稳定抬升后切回原始策略，继续执行放置。

**旧版单任务实验** 见 [早期窗口、无本体评分头与 Flow Matching 引导](selection_guide.md)。从原始 HDF5 重建索引后，使用同一份新版 `openpi-cf` 导出特征、训练并启动专用引导服务。梯度和仿真回放见 [验证指南](../eval/pick_guidance_validation.md)。

## 模型与输入

分两步运行，提取特征时直接加载 π0.5 checkpoint，不需要启动 WebSocket 服务。

1. **冻结 π0.5 backbone。** 使用当前仓库 `pi05_libero` 的输入变换，将主视角、腕部视角和每条样本的 `scoring_prompt` 送入 PaliGemma，取得图像与语言交互后的最后一层 prefix hidden states。同窗口换指令会重新编码。这里不调用动作采样或 action expert。
2. **训练动作评分头。** 默认输入冻结的上下文特征、当前 `state(8)`、实际执行的 `actions(5,7)`，输出一个标量。指定 `--state-mode none` 可去掉本体状态分支。默认使用宽度 128、4 个注意力头、2 层 self/cross attention，动作位置编码保留 5 步的顺序。

默认每个相机的 16×16 patch tokens 池化为 8×8，语言有效 tokens 均值池化为 1 个。总长度为 193：主视角 64、腕部 64、无效右腕占位 64、语言 1；无效右腕始终使用 false mask。图像沿用采集方向，不再次翻转。

`state/actions` 使用**去重训练窗口**的均值和标准差归一化，并将统计保存在 checkpoint。验证/测试不参与拟合，标准差下限为 0.01。动作归一化使用 JAX 运算，因此输出对原始控制动作的梯度保持连通。

训练输入不包含物体 ID、接触、仿真位姿、操作阶段标签或未来观测。这些信息只用于采样、监督和评估分组。评分是 pick 目标匹配分数，不是概率、完整任务成功率或 Q 值。

## 环境

使用运行 π0.5 的 **openpi-cf 环境（Python 3.11+）**；采集端 Python 3.8 的 LIBERO 环境不适合直接运行此模块。以下命令在仓库根目录执行，假设解释器位于 `openpi-cf/.venv/bin/python`。如果使用其他 conda/uv 环境，将它替换为对应解释器或激活后的 `python`。

补充 HDF5 依赖：

```bash
uv pip install --python openpi-cf/.venv/bin/python -r pick_scorer/requirements.txt
```

沿用 openpi 的 JAX/Flax/CUDA 依赖，不需要额外安装 CLIP 或 PyTorch 训练框架。本目录评分头使用 JAX。checkpoint 必须是该仓库可加载的 π0.5 **JAX checkpoint**，包含 `params/`、`assets/`；建议使用采集时同一份 LIBERO 权重。

如果导出启动时直接出现“段错误（核心已转储）”，可先在独立进程中检查依赖导入，无需加载权重：

```bash
openpi-cf/.venv/bin/python -X faulthandler -u -c \
  'import pick_scorer.export_features; from pick_scorer.encoder import _dependencies; _dependencies(); print("OpenPI imports OK")'
```

本机曾复现 OpenPI 原生依赖的导入顺序导致 `SIGSEGV`：先加载模型/tokenizer，再加载 checkpoint/data-loader 依赖会崩溃。编码器已与 `openpi-cf/scripts/serve_policy.py` 保持一致，在模型导入前预加载 checkpoint 依赖。若上述检查通过但实际导出仍崩溃，使用 `python -X faulthandler -u -m pick_scorer.export_features ...` 记录后续崩溃位置，继续区分权重加载与首次编码阶段的问题。

## Object04 单目标轨迹过滤和本体状态对照

从原始 HDF5 [重建偏好索引](../eval/build_pick_preferences.md)后，仅生成 `instruction_swap` 和 `cross_trajectory`。其他物体一旦出现抓握证据，该轨迹的全部窗口都会被排除。检查 `report.json` 的 `episode_exclusions` 和各划分的目标覆盖，再开始训练。此次重建会改变索引指纹，需导出一次新特征。只切换 `--state-mode` 并保持索引不变时，两次训练共用同一缓存。

以下是可独立运行的一组命令。先在装有 `tyro` 和 `h5py` 的采集环境运行离线处理，已有同名输出时请更换路径。

```bash
python eval/build_pick_preferences.py \
  --args.hdf5_path datasets/libero_cf_pick/object04_whole_complete.hdf5 \
  --args.output_dir datasets/libero_cf_pick/object04_whole_preferences_filtered
```

进入 openpi 环境后，在仓库根目录执行。两次从头训练使用相同特征、随机种子、动作和配对配置。该示例只评估 validation。

```bash
PREF=datasets/libero_cf_pick/object04_whole_preferences_filtered
FEAT=datasets/libero_cf_pick/object04_pi05_filtered_trainval_features.hdf5
python -m pick_scorer.export_features --preferences-dir "$PREF" \
  --checkpoint-dir /home/sen/.cache/openpi/openpi-assets/checkpoints/pi05_libero \
  --config-name pi05_libero --output "$FEAT"

for MODE in full none
do
  RUN="outputs/pick_scorer/object04_filtered_state_$MODE"
  python -m pick_scorer.train --state-mode "$MODE" --seed 7 \
    --preferences-dir "$PREF" --features "$FEAT" --output-dir "$RUN"
  python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
    --checkpoint "$RUN/best.npz" --split validation --output "$RUN/normal.json"
  python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
    --checkpoint "$RUN/best.npz" --split validation --ablate-actions --output "$RUN/masked.json"
  python -m pick_scorer.compare --full "$RUN/normal.json" --ablated "$RUN/masked.json"
done
```

`--state-mode full` 是原有默认配置。旧 checkpoint 沿用该配置。选择 `none` 后不创建本体投影层，评分和动作梯度不使用传入的 state 数值。为兼容现有接口，原始文件、缓存和调用参数仍保留 state。训练检查缓存元数据中 `discrete_state_input=False`，防止状态通过语言 token 进入模型。当前 `pi05_libero` 满足这一条件。评估从 checkpoint 读取配置，续训无本体模型时仍需传入 `--state-mode none`。

比较两个训练目录各自的 `normal.json`，判断去掉本体分支对离线排序的影响。每个目录内部再比较正常评估和屏蔽动作评估。如果无本体模型屏蔽动作后表现仍接近原值，主视角里的夹爪位置或腕部图像里的物体可能已经足够完成排序。还可以单独训练 `--state-mode none --action-mode none` 的纯视觉语言对照。离线排序无法单独说明动作梯度能改善在线抓取。

## 1. 导出训练与验证特征

先确认以下两个位置存在：

```text
datasets/libero_cf_pick/object04_whole_complete.hdf5
datasets/libero_cf_pick/object04_whole_preferences/manifest.json
```

偏好目录只存索引。若从 Linux 复制到其他机器，需要一并保留原 HDF5 与索引的相对位置。

把 `/path/to/pi05_libero_checkpoint` 替换为实际 checkpoint：

```bash
openpi-cf/.venv/bin/python -m pick_scorer.export_features \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --checkpoint-dir /path/to/pi05_libero_checkpoint \
  --config-name pi05_libero \
  --output datasets/libero_cf_pick/object04_pi05_trainval_features.hdf5
```

```bash
openpi-cf/.venv/bin/python -m pick_scorer.export_features \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --checkpoint-dir /home/sen/.cache/openpi/openpi-assets/checkpoints/pi05_libero \
  --config-name pi05_libero \
  --output datasets/libero_cf_pick/object04_pi05_trainval_features.hdf5
```

默认导出 `train validation`。旧版 Object04 索引有 **1,086 个 match**（952 train、134 validation），重新过滤后的数量以新索引为准。每个 match 独立编码，首次 JAX 编译可能较慢。导出会验证源 HDF5 SHA256，并扫描 checkpoint 的权重与归一化资产来记录内容标识。输出路径必须不存在。中断文件不会标记为 complete，需要使用新路径重新导出。

缓存保留 `match_ids/window_ids/splits/context/context_mask/state/actions`。context 为 float16，训练时转 float32；state/actions 为 float32。缓存绑定整套偏好索引的指纹。参数或资产文件在加载期间发生变化会报错。

## 2. 训练评分头

```bash
openpi-cf/.venv/bin/python -m pick_scorer.train \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --features datasets/libero_cf_pick/object04_pi05_trainval_features.hdf5 \
  --output-dir outputs/pick_scorer/object04_pi05 \
  --epochs 30 \
  --batch-size 16
```

这一步只读取特征缓存，不重新加载 π0.5 或原始图像。默认学习率 1e-4、AdamW weight decay 1e-4、梯度范数裁剪 1.0、早停 patience 8。每轮默认采样 `ceil(训练 pair 数 / batch_size)` 个 batch，使用有放回均衡采样。

新版 VLM 和联合索引采用 `task_target_v1`，依次平衡以下层级。

```text
task_key → pair_type → 正侧目标实例 → phase → 正侧轨迹 → 正侧窗口 → pair
```

每个有偏好对的任务获得相同的总采样概率。任务内两类偏好都有时各占一半，只有换指令对时全部分给这一类。基础分布把每个正窗口的概率平分给其负例。旧索引保留原有的偏好类型、场景与目标联合分组。新版评估将任务编号与实例 ID 共同作为目标标识，避免在不同布局间混淆同名黑碗。

新版混合索引在 manifest 中声明 `pair_sampling=motion_priority_v1`。仅在训练时对基础概率乘以下列系数，每对取一个档位。标注定义见[分阶段标注](../eval/build_vlm_preferences.md)。

| 档位 | 判定 | 相对系数 |
|---|---|---:|
| reversal | 仅按起始距离会排错，运动支持正侧 | 6 |
| close | 起始距离差不超过 20 mm，运动支持正侧，且未归入 reversal | 4 |
| standard | 其他有运动支持的常规比较 | 1 |
| weak | 缺少运动支持、起步段仍有未区分的候选，或近物段容易判断的比较 | 0.5 |

同一任务、偏好类型和正目标内重新归一化。每个正窗口的全部配对合计概率最多为组内窗口平均值的 3 倍。系数不参与 loss，几何字段不进入模型。验证和测试逐对评估。训练时查看 `run.json` 中的 `priority_sampling.by_type` 和 `history.jsonl` 的 `sampled_priority_counts`。前者的 `before` 和 `after` 在相同偏好集合上比较重采样前后的期望占比，后者记录每轮实际抽样次数。诊断标志 `close_start` 与 `static_wrong_supported` 可重叠。

默认索引使用[接近趋势标注](../eval/build_pick_preferences.md)。强监督窗口权重 1，弱监督窗口权重 0.5，两种偏好对均用两侧较小的权重计算训练损失。弱监督仅在离线标注时参考后续两窗。特征导出仍然用起始观测和评价指令，训练读取当前窗口的 5 步动作。验证和早停指标不按置信度加权。切换索引后需重新导出特征并训练。

两类窗口共享 `directed_motion` 阶段，使用分层均衡采样。建索引时加 `--args.directional.version v1` 可复现原来的单窗口规则。更早的 `--args.label_mode legacy` 可复现按目标选择、接近、抓取前、抓取分配 45%、35%、15%、5% 的方案。实际期望值见 `run.json` 的 `phase_sampling.expected`，各轮计数见 `history.jsonl` 的 `sampled_phase_counts`。

损失为 Bradley–Terry 排序损失：

```text
mean(pair_weight * softplus(-(positive_score - negative_score)))
+ 0.001 * mean(score ** 2)
```

`pair_weight` 取两侧较小的 `label_weight`，保留已有 grasp=0.5 的弱监督权重。`instruction_swap` 两侧共享同一窗口、使用不同的指令条件特征；`cross_trajectory` 两侧始终使用各自观测、state 和动作。没有将负侧动作接到正侧观测上。

## 3. 看哪些指标

终端默认只显示简洁摘要，完整分组与来源字段继续保存在 JSON 中。训练每轮显示 `train_objective`、`val_bal_acc`、`val_bal_loss`、早停等待轮数及 BEST 标记：

| 终端名称 | 原 JSON 字段 | 含义 |
| --- | --- | --- |
| `train_objective` | `history.jsonl` 的 `train_loss` | 均衡采样后的优化目标，包含弱标签权重与分数正则 |
| `val_bal_acc` / balanced accuracy | `macro_type_target_accuracy` | 类型×目标等权的偏好排序准确率 |
| `val_bal_loss` / balanced loss | `macro_type_target_loss` | 类型×目标等权的未加权偏好排序损失 |

训练目标和验证 loss 的采样/权重/正则不同，不应直接比较两者绝对大小。验证准确率达到 100% 表示现有偏好对全部排对，不表示抓取成功率为 100%，也不证明模型需要动作输入。

训练只使用 train 更新参数，validation 选择 best 和早停，**不会自动评估 test**。输出目录包含：

| 文件 | 内容 |
| --- | --- |
| `run.json` | 数据、编码器内容标识、模型和优化器配置、设备、选择标准 |
| `normalization.json` | 仅由 train 拟合的 state/action 统计 |
| `history.jsonl` | 每轮训练损失、完整验证指标和耗时 |
| `validation_metrics.json` | 最近一轮验证结果 |
| `best.npz` | 最佳验证模型、优化器、归一化和来源元数据 |
| `last.npz` | 最近完成轮次，用于恢复 |
| `status.json` | 完成/中断状态和轮次 |

最佳模型优先比较 `macro_type_target_accuracy`：对非空的“配对类型 × 正目标”单元等权平均；准确率相同时比较这些单元的平均 loss。同分 pair 按 0.5 计分。

同时保留总体 pair accuracy、各 pair_type、各目标、各 phase 和按正侧初态分组的指标。初态指标是描述性汇总，交叉对的负侧仍可能来自另一个初态。评估不重采样、不套训练的置信度权重；不同子集的计数同时保留。

旧版 Object04 验证集的 salad 只覆盖一个初态，固定偏好 BBQ 的规则在这批数据上的 `instruction_swap` 原始 accuracy 约为 79.1%。重新筛选后请按新索引核查初态和类别分布。

## 4. 恢复训练

```bash
openpi-cf/.venv/bin/python -m pick_scorer.train \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --features datasets/libero_cf_pick/object04_pi05_trainval_features.hdf5 \
  --output-dir outputs/pick_scorer/object04_pi05 \
  --epochs 50 \
  --resume
```

`--epochs` 表示总目标轮次。恢复时需要保持 batch size、每轮步数、学习率、模型结构等配置一致；若首次修改过默认值，恢复命令也需提供。允许调整目标轮次和 patience；若已早停，需要显式增加 patience 才能继续。

恢复使用 `last.npz`，校验偏好指纹、实际训练缓存 SHA256、编码器身份及训练配置。不会覆盖其他输出目录。中途终止会从最近完成的 epoch 继续，同一 seed/epoch 重建相同采样。

## 5. 动作依赖诊断

对已训练模型移除动作输入，观察验证指标变化：

```bash
openpi-cf/.venv/bin/python -m pick_scorer.evaluate \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --features datasets/libero_cf_pick/object04_pi05_trainval_features.hdf5 \
  --checkpoint outputs/pick_scorer/object04_pi05/best.npz \
  --split validation --ablate-actions \
  --output outputs/pick_scorer/object04_pi05/validation_without_actions.json
```

该选项把归一化后的动作特征置零，是推理扰动诊断。更完整的“只看观测”对照应另建输出目录，用 `train --action-mode none` 从头训练；模型会保留图像、语言和 state，但完全移除动作数值输入。这两种检查不能互相替代。

评估默认显示主要指标和两类配对的简表，按配对类型展示的指标也对目标类别等权。完整 JSON 仍写入 `--output`；需要在终端打印全部字段时追加 `--verbose-json`。摘要明确区分“训练模式 full”和“评估时动作屏蔽”，避免把消融结果的 `action_mode=full` 误读为没有执行消融。

已有正常和消融评估文件时，可以直接比较，无需重新运行模型：

```bash
RUN="outputs/pick_scorer/object04_pi05_no_triton_check"  # 改为实际训练输出目录
python -m pick_scorer.compare \
  --full "$RUN/validation_best.json" \
  --ablated "$RUN/validation_best_without_actions.json"
```

对比命令只需要 Python 标准库。准确率差按百分点显示，方向是“正常−屏蔽动作”；loss 差也按“正常−屏蔽动作”计算，正值表示屏蔽后 loss 更低。旧 JSON 可以读取；如果缺少 checkpoint 内容指纹，会说明身份校验的范围，不能仅凭相同 epoch 证明两个文件使用同一份权重。新评估文件额外记录 checkpoint、偏好索引和 pair 集合的指纹，比较时拒绝不一致的输入。

如果两次排序准确率相同且消融 loss 不更差，当前评估没有体现动作输入的排序收益；这不等于证明所有动作梯度为零或在线引导无效。当前 `instruction_swap` 可通过观测与指令匹配完成，`cross_trajectory` 两侧观测也不同，因而都可能由不依赖动作的函数完成。下一步证据应包括独立训练的无动作模型，以及固定观测和指令下、经执行验证的不同候选动作比较。

## 6. 最终测试（确定配置后显式运行）

先使用同一 checkpoint 和 pool 配置导出 test，默认训练导出不包含它：

```bash
openpi-cf/.venv/bin/python -m pick_scorer.export_features \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --checkpoint-dir /path/to/pi05_libero_checkpoint \
  --output datasets/libero_cf_pick/object04_pi05_test_features.hdf5 \
  --splits test

openpi-cf/.venv/bin/python -m pick_scorer.evaluate \
  --preferences-dir datasets/libero_cf_pick/object04_whole_preferences \
  --features datasets/libero_cf_pick/object04_pi05_test_features.hdf5 \
  --checkpoint outputs/pick_scorer/object04_pi05/best.npz \
  --split test \
  --output outputs/pick_scorer/object04_pi05/test_metrics.json
```

评估输出包含汇总 JSON 和对应的 `_pairs.jsonl` 逐对分数。编码器的权重、模型配置、相关源码和池化配置必须与训练缓存一致。文件已存在时拒绝覆盖。

## 动作梯度接口

```python
import numpy as np
from pick_scorer.encoder import Pi05Encoder
from pick_scorer.inference import PickScorer

encoder = Pi05Encoder("pi05_libero", "/path/to/pi05_libero_checkpoint")
scorer = PickScorer("outputs/pick_scorer/object04_pi05/best.npz")
# observation 包含当前 image、wrist_image、state 和当前评价 prompt。
context, mask = encoder.encode(observation)
if encoder.metadata != scorer.metadata["encoder"]:
    raise ValueError("在线编码器与训练使用的编码器不同")
values = scorer(context[None], mask[None], observation["state"][None], candidate_actions[None])
grad = scorer.action_gradient(context[None], mask[None], observation["state"][None], candidate_actions[None])
# values: (1,)，grad: (1,5,7)，candidate_actions 为原始控制动作坐标。
```

这是对**干净、实际控制动作坐标**的评分梯度。[在线服务](serve_guided.py) 复用当前指令的 π0.5 特征，在去噪动作估计上调用一次 `action_gradient`，再按链式法则映射回策略坐标。在线无需提供其他物体或另一条指令。参见[单指令实验步骤](selection_guide.md)。

## 工程验证

```bash
openpi-cf/.venv/bin/python -m unittest discover -s pick_scorer/tests -v
```

测试覆盖均衡采样、分组指标、源与权重内容标识、缓存契约、归一化隔离、JAX 梯度与有限差分、优化更新、断点恢复和显式评估。编码器测试使用明确的替身和合成特征；它们仅验证工程连接，不是 π0.5 的真实训练或机器人实验结果。生产编码器没有替身回退路径。
