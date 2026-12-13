# 基于冻结 π0.5 的 Pick Action Scorer

本目录接收 `build_pick_preferences.py` 的输出，实现特征导出、偏好训练、验证、断点恢复和动作梯度计算。原始 HDF5、偏好索引以及 π0.5 权重保持只读。

## 模型与输入

分两步运行，提取特征时直接加载 π0.5 checkpoint，不需要启动 WebSocket 服务。

1. **冻结 π0.5 backbone。** 使用当前仓库 `pi05_libero` 的输入变换，将主视角、腕部视角和每条样本的 `scoring_prompt` 送入 PaliGemma，取得图像与语言交互后的最后一层 prefix hidden states。同窗口换指令会重新编码。这里不调用动作采样或 action expert。
2. **训练动作评分头。** 输入冻结的上下文特征、当前 `state(8)`、实际执行的 `actions(5,7)`，输出一个标量。默认使用宽度 128、4 个注意力头、2 层 self/cross attention；动作位置编码保留 5 步的顺序。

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

默认导出 `train validation`，当前这批数据应有 **1,086 个 match**（952 train、134 validation）。每个 match 独立编码，首次 JAX 编译可能较慢。导出会验证源 HDF5 SHA256，并扫描 checkpoint 的权重与归一化资产来记录内容标识；输出路径必须不存在。中断文件不会标记为 complete，需要使用新路径重新导出。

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

为处理当前 BBQ/salad 不平衡，采样依次平衡：

```text
pair_type → (scene, 正侧目标类别) → phase → 正侧轨迹 → 正侧窗口 → pair
```

当前两种 pair_type 的总采样权重各为 0.5，同一类型内 BBQ/salad 总权重各半。这是概率平衡，不保证每个 mini-batch 的个数完全相同。相同轨迹切出更多窗口或给正窗口增加更多负例，都不会自动放大其所属层级的总权重。

损失为 Bradley–Terry 排序损失：

```text
mean(pair_weight * softplus(-(positive_score - negative_score)))
+ 0.001 * mean(score ** 2)
```

`pair_weight` 取两侧较小的 `label_weight`，保留已有 grasp=0.5 的弱监督权重。`instruction_swap` 两侧共享同一窗口、使用不同的指令条件特征；`cross_trajectory` 两侧始终使用各自观测、state 和动作。没有将负侧动作接到正侧观测上。

## 3. 看哪些指标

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

当前验证集的 salad 只覆盖一个初态，指标仍会波动。`instruction_swap` 的原始 accuracy 不能单独作为效果判断：固定偏好 BBQ 的规则在这批验证数据上约为 79.1%。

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

这是对**干净、实际控制动作坐标**的评分梯度。训练没有加入 flow timestep 或含噪动作；后续接入 π0.5 flow matching 时，需要明确去噪动作估计，以及 flow 动作空间到控制动作空间的变换及其链式求导。此接口本身不等于已验证在线引导有效。

## 工程验证

```bash
openpi-cf/.venv/bin/python -m unittest discover -s pick_scorer/tests -v
```

测试覆盖均衡采样、分组指标、源与权重内容标识、缓存契约、归一化隔离、JAX 梯度与有限差分、优化更新、断点恢复和显式评估。编码器测试使用明确的替身和合成特征；它们仅验证工程连接，不是 π0.5 的真实训练或机器人实验结果。生产编码器没有替身回退路径。
