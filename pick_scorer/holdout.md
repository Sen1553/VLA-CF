# 跨套件训练和整任务留出

在仓库根目录执行。先按[标注流程](../eval/build_vlm_preferences.md)分别生成三个 suite 的偏好目录，训练用计划应包含 `--splits train validation`。希望覆盖留出任务的全部初态时，加上 `test`，并检查窗口采样上限及 API 成本。只有训练集投票的旧试验可以合并审计，但无法提供早停验证集。

## 1. 先合并偏好索引

下面的例子以 Spatial 10 为留出任务。将 `PILOT` 设为三个偏好目录的上级目录。

```bash
PILOT=datasets/libero_cf_pick/hybrid_v3
PREF="$PILOT/holdout_spatial10"

python -m pick_scorer.holdout \
  --preferences-dirs "$PILOT/object_preferences" "$PILOT/ood_preferences" "$PILOT/spatial_preferences" \
  --holdout spatial:10 \
  --output-dir "$PREF"
```

- `--holdout` 接受从 1 开始的 BDDL 编号或完整 `task_key`，可一次指定多个任务，例如 `--holdout ood:05 ood:13 spatial:13`。省略此参数会合并各套件并保留原始划分。
- 指定留出任务后，该任务所有**已入对**的样本统一进入 test。其他任务只保留原 train 和 validation，排除其 test，避免混入留出结果。合并不会自动标注未投票的窗口，也不会跨套件新建偏好对。
- 按 `split_group_id` 保护相同的源场景和初态。若有冲突，依次优先保留 test、validation、train。偏好对任一侧涉及受保护初态，就剔除较低优先级的整对。OOD 05、OOD 13、Spatial 13 在当前数据里共享一批初态，单独留出其中一个可能同时减少其余两个的训练样本。
- `report.json` 给出逐任务配对数、共享初态剔除数及各划分的初态、轨迹、窗口和偏好对统计。开始训练前确认 train、validation、test 都有偏好对。检查各划分的 `cross_by_task`，它列出实际提供跨轨迹对的任务和数量。零个跨轨迹对时只能检查换指令排序。
- 输出是新的训练索引，沿用原始 HDF5，保留父索引路径、指纹与 `original_split`。切换留出任务时使用新的索引、特征文件和训练目录。
- 混合 v2 和 v3 索引均保留 `motion_priority_v1`，合并时需各套件使用相同采样策略。建议同一实验使用同一版本的标注计划。合并报告中 `priority_sampling.by_type` 给出最终训练集的期望抽样分布。查看每种偏好的 `flags.close_start` 及 `flags.static_wrong_supported` 即可比较调整前后的占比。

### 可选实验，减少只当负例的目标

合并时加 `--limit-one-sided-swaps`。以下命令复用三套已有的偏好索引，不调用 VLM。默认不加此参数时保留全部原始 Swap。

```bash
PILOT=datasets/libero_cf_pick/hybrid_trial_10_v3
PREF="$PILOT/combined_limited"
python -m pick_scorer.holdout \
  --preferences-dirs "$PILOT/object_preferences" "$PILOT/ood_preferences" "$PILOT/spatial_preferences" \
  --limit-one-sided-swaps \
  --output-dir "$PREF"
```

整任务留出及共享初态过滤后，在同一任务、同一场景布局的训练对里查找负目标是否也作为正例出现。没有正例的 Instruction Swap 记为单侧。限量时按任务轮流挑选，尽量分散到不同窗口，优先保留非弱监督、VLM 复核和运动证据较强的比较。删减后重新检查正例覆盖。Cross Trajectory、验证集和测试集不参与删减。

单侧对数及其预期抽样占比均至多占**合并后训练集所有 Swap 的 25%**。这个实验值允许某些任务只有单侧对，抽样时允许调整各任务的总权重。单个 batch 的比例会波动。若没有足够的双侧对，可能不保留单侧对。若训练对因此全部消失，命令会报错。

查看 `report.json` 的 `swap_limit` 和 `pairs_by_task`。换留出任务时，请从三个原始偏好索引重新合并。小试验仅有 train，适合核查分布。正式训练需包含 validation，并为新索引重新导出特征。

## 2. 导出特征并训练同一个 Scorer

在同一个 Bash 窗口从采集环境切换到 OpenPI 环境，按实际位置设置 `PI`。为方便复用同一个特征缓存，导出时指定全部三个划分。训练仅使用 train 拟合归一化参数和模型，按 validation 早停和选取最佳 checkpoint。

```bash
deactivate
source openpi-cf/.venv/bin/activate
export PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_triton_gemm=false"

PI="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
FEAT="$PILOT/holdout_spatial10.hdf5"
RUN=outputs/pick_scorer/holdout_spatial10

python -m pick_scorer.export_features --preferences-dir "$PREF" \
  --checkpoint-dir "$PI" --config-name pi05_libero \
  --splits train validation test --output "$FEAT"

python -m pick_scorer.train --preferences-dir "$PREF" --features "$FEAT" \
  --state-mode none --action-mode full --output-dir "$RUN"
```

## 3. 在同一留出集做动作消融

模型和超参数确定后，再运行以下命令。两次评估共用相同的 checkpoint、图像、指令和偏好对。第二次将标准化后的动作置零。

```bash
python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
  --checkpoint "$RUN/best.npz" --split test --output "$RUN/test.json"

python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
  --checkpoint "$RUN/best.npz" --split test --ablate-actions --output "$RUN/test_masked.json"

python -m pick_scorer.compare --full "$RUN/test.json" --ablated "$RUN/test_masked.json"
```

重点看两类偏好对各自的准确率与损失变化。汇总按偏好类型和任务内目标实例等权，逐任务的 raw 行是该任务内全部偏好对的直接平均。屏蔽动作后表现下降，说明模型对动作输入敏感。由于置零也可能引起输入分布变化，建议预先确定以下无动作基线，在同一份特征上从头训练并在同一个留出集上评估。

```bash
BASE=outputs/pick_scorer/holdout_spatial10_no_actions
python -m pick_scorer.train --preferences-dir "$PREF" --features "$FEAT" \
  --state-mode none --action-mode none --output-dir "$BASE"
python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
  --checkpoint "$BASE/best.npz" --split test --output "$BASE/test.json"
```

将这次结果与 `$RUN/test.json` 对比。`pick_scorer.compare` 只接收同一 checkpoint 的正常与屏蔽动作结果。若无动作模型也能取得接近的表现，说明当前评估可能受到画面或指令偏差影响。离线偏好准确率和消融结果无法单独证明引导梯度能提高实际抓取成功率。
