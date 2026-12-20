# Spatial 10 五步动作引导消融

从 VLA-CF 仓库根目录逐段执行。适用于已经完成 XYZ 0.05 回放的 Spatial 10 两只黑碗实验。使用原采集环境和原始 HDF5，无需启动策略服务或导出新特征。

## 1. 同步并设置变量

把 spatial10_ablation_v1.zip 传到 sen1553 的家目录。解压将更新 eval 和 pick_scorer 的同名代码文件，并创建 outputs 下的消融目录。已经同步好代码和预生成目录时可以省略解压命令。保留原有 HDF5、梯度记录与回放结果。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
unzip -o "$HOME/spatial10_ablation_v1.zip"
```

```bash
LAB="$PWD/libero-cf-3820/bin/python"
V3="$PWD/datasets/libero_cf_pick/hybrid_v3_full"
PREF="$V3/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
G="$RUN/gradient_spatial10_xyz"
A="$RUN/ablation_spatial10_v1"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ls -lh "$LAB" "$PREF/manifest.json" "$A/manifest.json" "$A/xy05.jsonl"
```

已准备好回放计划和原始 xyz05 结果，直接执行第 2 步。使用原实验相同的 MuJoCo 渲染环境和 GPU 设置。重新开终端仅需恢复变量与下面的函数，已经生成结果的组不要重复执行。

## 2. 先验证输入，再试跑 5 个窗口

```bash
REPLAY=(nice -n 10 "$LAB" -u -m eval.replay_pick_guidance --preferences-dir "$PREF")
run_ablation() {
  local name="$1"
  "${REPLAY[@]}" --replay-input "$A/$name.jsonl" --output "$A/$name.json"
}
```

```bash
"${REPLAY[@]}" --replay-input "$A/xy05.jsonl" \
  --validate-only --output "$A/checked_xy05.json"
```

```bash
"${REPLAY[@]}" --replay-input "$A/xy05.jsonl" \
  --limit 5 --output "$A/pilot_xy05.json"
```

输入校验应显示 254 行。试跑检查 overall.complete 是否为 5。发现复现失败时先检查 skipped、采集环境与源文件，避免放宽容差。试跑不参与正式汇总。

## 3. 时机与引导坐标

```bash
run_ablation xy05
```

完整回放 254 个窗口。原 XYZ 0.05 结果已经放在 xyz05.json，直接与新 XY 0.05 配对。可以先执行第 6 步查看这部分结果。

## 4. 强度

以下每组使用相同的 112 个 early 和 middle 窗口。逐条执行，前一条完成再执行下一条，避免并发仿真。

```bash
run_ablation xy10
run_ablation xy20
```

```bash
run_ablation xyz10
run_ablation xyz20
```

xy05 与 xyz05 的相同 112 个窗口也会参与强度比较。05、10、20 分别对应 0.05、0.10、0.20。预算是整个五步窗口中启用分量的 L2 总范数上限，单位为控制命令值。原始动作保持不变。投影后归一化，随机对照使用同一掩码并匹配限幅后的实际范数。每个窗口使用固定种子，每个引导分支有一个等幅随机对照。

## 5. 单次引导持续步数

```bash
run_ablation xy05_k1
run_ablation xy05_k3
```

每个窗口的 5 步动作全部执行。K 为 1、3、5 时，修改前 1、3、5 个控制步的 XY，余下控制步保持原值。K=5 已有 xy05 结果。固定总预算 0.05，较短的引导会把预算集中到较少控制步。该实验没有改变 Flow Matching 去噪迭代次数，也没有连续改变多个重规划窗口。

## 6. 汇总

```bash
"$LAB" -m eval.ablate_pick_guidance summarize --work-dir "$A"
```

运行会刷新本目录的 summary.csv 与 summary.json，保留单组回放结果。支持中途汇总，pending 显示未运行的组。所有实验结束后应无待运行配置。只纳入同一比较中各组都完整复现的窗口。终端优先打印原抓错组，CSV 同时包含原抓对组。summary.csv 可直接用 Excel 打开。

| 问题 | 选取行 | 比较 |
|---|---|---|
| 何时引导 | pool=timing | 同一个 config 比较 all、only_early、only_middle、only_early_middle、only_near |
| 各阶段局部效果 | pool=timing | within_early、within_middle、within_near 表示各自阶段内的均值 |
| 改动哪些坐标 | pool=factor | xyz05 与 xy05，或同一强度的 XYZ 与 XY |
| 扰动强度 | pool=factor | 各轴组内独立比较 05、10、20 |
| 控制步数 | pool=factor | xy05_k1、xy05_k3、xy05 |

- collection_branch=alternate 对应实际抓错，matched 对应实际抓对。前者用来检查纠偏，后者检查可能的副作用。
- gain_mm 是朝原指令目标的三维相对增益。相对进展等于正确物体的接近量减去另一物体的接近量。增益为引导相对原动作的变化量。
- gain_over_random_mm、gain_over_swap_mm 分别比较等幅随机扰动和另一指令引导。xy_gain_mm 只在水平方向测量。主指标优先看三维增益及相对随机的增益。
- initially_wrong、flipped_to_correct 是局部三维相对进展原本为负的窗口数和其中变为正的数量。轨迹最终抓错不代表其中所有五步窗口都偏错。
- state_mean_mm 先按初态求均值，再等权平均。positive_initial_states 为均值为正的初态数。多窗口共享轨迹，论文中应同时报告独立初态数。
- vs_xyz05_mm、vs_xy05_mm 为相同窗口下三维增益相对参考配置的变化。below_budget 为实际扰动小于计划预算的活跃窗口数。
- only_* 使用整个比较组作为分母，未激活窗口沿用原动作，增益计 0。within_* 仅在激活窗口内取均值。两者回答不同问题，不能混作同一口径。无引导的增益为 0。

## 7. 仅在需要重新生成计划时使用

已解压预生成目录即可跳过。以下命令在另一个新目录重建计划。适合只同步代码、没有复制预生成目录的情况。已有完整回放、未限幅的 XYZ 0.05 基线和原套件投票文件时可直接运行。重建后从第 2 步开始。

```bash
A="$RUN/ablation_spatial10_rebuilt"
"$LAB" -m eval.ablate_pick_guidance prepare \
  --replay-input "$G/bowls.jsonl" --baseline "$G/replay.json" \
  --votes "$V3/spatial_preferences/vlm_votes.jsonl" \
  --work-dir "$A"
```

原投票使用窗口 ID 和候选对象对联合匹配，允许合并前后的 split 不同。也可把 --votes 及其参数换成 --phase-csv "$RUN/analysis/spatial10_pairs.csv"。预生成包用该分析表，并已独立复算几何阶段，254 个标签全部一致。若要每一组都覆盖全阶段，重建时增加 --all-windows 并改用新的输出目录。

## 解读边界

本轮按 V3 的距离比例回顾性分组。比例等于窗口起点末端到实际抓起物体的距离除以初始距离。initial 为比例至少 0.95，early 为 [0.80, 0.95)，middle 为 (0.60, 0.80)，near 为不超过 0.60。early 和 middle 合计 112 个窗口，来自 18 个初态。其中 80 个窗口来自原抓错轨迹，32 个来自原抓对轨迹。全量 254 个窗口来自 20 个初态。

这里只验证单窗口的局部方向。几何阶段使用了最终抓起对象，在线推理不可直接使用这一标签。若据此选择超参数，Spatial 10 应记作探索集。正式闭环消融需使用推理时可得的时机规则，固定相同初态和策略噪声，在未用于选参的任务或初态上验证首次稳定抓对率、误抓率及未抓率。动作扰动范数也不能直接当作在线速度场的引导系数。
