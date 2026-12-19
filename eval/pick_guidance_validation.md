# Object04 语言引导梯度验证

先检查更换指令能否改变动作梯度，再用 LIBERO-CF 验证沿梯度调整动作后，夹爪是否更靠近指令指定的物体。以下命令在仓库根目录运行，使用已训练的 Scorer 和验证集，不需要启动策略服务。输出文件已存在时请更换文件名。

## 1. 在 openpi 环境中导出梯度和回放计划

使用训练时的偏好索引、包含 validation 的特征缓存和同一次训练的 `best.npz`。

```bash
PREF=datasets/libero_cf_pick/object04_selection_preferences
FEAT=datasets/libero_cf_pick/object04_selection_features.hdf5
RUN=outputs/pick_scorer/object04_selection_none
python -m pick_scorer.gradient_diagnostics \
  --preferences-dir "$PREF" --features "$FEAT" --checkpoint "$RUN/best.npz" \
  --split validation --step-norm 0.05 --xyz-limit 1.0 --seed 7 \
  --output "$RUN/gradients.json" --replay-output "$RUN/replay.jsonl"
```

每个 `instruction_swap` 固定同一观测和原始 5 步动作，在两条评价指令下独立计算 `∇ₐ S(O, L, A)`。换指令是离线诊断手段。在线服务始终只使用用户给出的指令。匹配指令对应实际抓取物体，可能与采集指令不同。新版回放计划包含五个分支。

| 分支 | 5 步动作的处理 |
| --- | --- |
| `original` | 保持原始动作 |
| `matched` | 沿实际抓取物体对应指令的评分梯度调整 |
| `alternate` | 沿换成另一物体后的指令的评分梯度调整 |
| `matched_random` | 与限幅后的 matched 扰动等范数的随机对照 |
| `alternate_random` | 与限幅后的 alternate 扰动等范数的随机对照 |

只修改 XYZ 平移，保留旋转和夹爪命令。`--step-norm` 限制整个 5×3 平移扰动的 L2 范数，单位为控制器命令值。`--xyz-limit` 限制每个平移分量的绝对值。零梯度对应的动作保持不变。这一步检验局部方向。在线引导修改归一化动作坐标中的速度场，`--strength` 与此处的 `--step-norm` 不能直接换算。

可选参数 `--object-pair ID1 ID2` 会同时筛选这两个实例之间的双向指令比较。默认诊断所有 Instruction Swap。若原始动作的 XYZ 已经超界，程序保留原始梯度统计，仅从回放计划中排除该窗口。查看 `gradients.json` 的 `replay.exported_pairs`、`replay.skipped_windows`、`replay.max_abs_xyz` 和 `replay.eligible_by_target` 核对覆盖情况。`replay.skipped` 逐对记录峰值所在的轴和窗口内步号，步号从 0 起算。若全部超界，程序会保存报告并退出，不生成空回放计划。

先看 `gradients.json` 的 `warnings`、`by_target` 和 `by_phase.target_selection`。其中 `by_target` 按实际抓取对象分组。关注独立初态数 `initial_states`，两条指令各自的梯度非零比例 `matched_nonzero_rate`、`alternate_nonzero_rate`，以及梯度方向的平均余弦 `mean_raw_cosine`。余弦只统计两侧梯度都有效的样本。两条指令的动作方向可以含有相同的接近或下降分量，不要求梯度反向。方向是否有效需要回放验证。

## 2. 在采集环境中校验输入

确保偏好索引引用的原始 HDF5 可读取。切换终端后重新设置以下变量。

```bash
PREF=datasets/libero_cf_pick/object04_selection_preferences
RUN=outputs/pick_scorer/object04_selection_none
python -m eval.replay_pick_guidance \
  --preferences-dir "$PREF" --replay-input "$RUN/replay.jsonl" \
  --validate-only --output "$RUN/replay_inputs_checked.json"
```

此步检查索引和源文件指纹、动作窗口对齐、XYZ 边界和两组随机对照的范数。它不加载模拟器，也不评价动作效果。回放程序仍能读取旧版 v1 文件。检查直接引导时请用第 1 步新生成的 v2 文件。

## 3. 在 LIBERO-CF 中回放

优先用少量目标选择窗口检查仿真能否复现原轨迹。

```bash
python -m eval.replay_pick_guidance \
  --preferences-dir "$PREF" --replay-input "$RUN/replay.jsonl" \
  --phase target_selection --limit 10 --output "$RUN/replay_selection_10.json"
```

若验证集没有 `target_selection`，可改用 `--phase approach` 检查流程，早期选物效果仍待验证。去掉 `--limit` 可运行该阶段的全部窗口。再去掉 `--phase target_selection` 可查看全阶段及分阶段结果。每次另选输出文件。

每个分支都从原始初态重置、执行等待动作、重放完整动作前缀。先检查报告中 `overall.complete`、`initial_states` 和 `skipped`。历史状态、控制器或原始动作回放失配，以及未执行满 5 步的情况都会导致整组跳过。可在 `cases` 中查看失败分支和原因。若全部跳过，程序写入报告后以非零状态退出。

### 如何判断方向是否有效

**优先查看 `by_phase.target_selection.by_collection_branch.alternate`。** 例如采集时指令是 salad，实际抓起 BBQ，原始指令对应 `alternate`。这个分组可以检验直接使用 salad 的评分梯度能否修正原动作。再检查 `by_collection_branch.matched`，看引导是否会破坏已经正确的动作。

回放从 HDF5 读取 `collection_prompt`，与两侧评价指令做精确文本匹配。若两侧均不相符，记入 `neither_pairs`。多目标时一个窗口可对应多条配对，统计按完整配对等权计算，同时报告去重后的 `windows`。固定窗口起点的物体中心，用夹爪到物体距离的缩短量表示进展。指令物体的进展减去另一物体的进展得到相对进展。比较物体只用于测量。

| `overall` 或 `by_phase` 中的指标 | 含义 |
| --- | --- |
| `mean_absolute_gain_mm` | 相比原始动作，夹爪朝指令物体多接近多少毫米 |
| `mean_absolute_gain_over_random_mm` | 相比等范数随机扰动，朝指令物体多接近多少毫米 |
| `mean_relative_gain_mm` | 相比原始动作，三维相对进展平均增加多少毫米 |
| `mean_relative_xy_gain_mm` | 桌面 XY 平面的平均增益，便于检查左右转向 |
| `positive_fraction` | 三维相对增益大于零的完整回放组占比 |
| `mean_relative_gain_over_random_mm` | 相比各自等范数随机扰动的三维相对进展增益 |

相对进展改善也可能仅仅源于远离另一物体，因此请同时检查绝对进展。最终指令遵循能力仍需通过[在线抓取对照实验](../pick_scorer/selection_guide.md)验证。
