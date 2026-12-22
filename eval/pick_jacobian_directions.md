# 五步动作的雅可比转置方向验证

本实验检验一个问题。从同一段原始动作出发，给定两个不同的目标位置，使用各自的 `J.T @ u` 修正动作，实际回放的末端是否分别更接近对应物体？

沿用 [正向校准](pick_jacobian.md) 的 `plan.json`、训练回放 `cases/train/`、`fit.json`、`jacobian.npz`、偏好索引和原始 HDF5。只重放计划里的 validation 窗口，按原计划每窗使用一组 Instruction Swap。无需重新拟合、采集、标注或启动 π0.5。下列步骤按三个套件各 10 个验证窗口、XY、五步联合扰动范数 0.05 编写。

## 1. Ubuntu 环境

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
LAB="$PWD/libero-cf-3820/bin/python"
J="$PWD/outputs/pick_scorer/hybrid_v3_full/jacobian_xy_r005_seed7_v1"
D="$J/directions_xy_r005_seed7"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
DIRTEST=(nice -n 10 "$LAB" -u -X faulthandler -m eval.validate_pick_jacobian_directions)
REPLAY_DIR=("${DIRTEST[@]}" replay --work-dir "$J" --output-dir "$D" --step-norm 0.05 --seed 7)
```

`--work-dir` 指向已有校准目录，`--output-dir` 单独存放本次实验。默认继承原计划的扰动半径和种子，也可显式指定。改变参数时使用新的输出目录并重新定义 REPLAY_DIR。若拟合时另设了 `--model-dir`，回放和汇总时都需带上。移动过索引时，给 replay 加 `--preferences-dir "$PREF"`，索引内容必须相同。

## 2. 检查和试跑

```bash
"${REPLAY_DIR[@]}" --validate-only
"${REPLAY_DIR[@]}" --suite object --limit 1
```

第一条只读数据和检查动作，成功时显示 `validated` 数量。第二条真实回放一个窗口，查看 `complete` 和 `skipped`。每个窗口需要 10 个分支，分支之间重置环境、恢复同一初态并重放同一历史。原始分支校验实测轨迹。某一分支越界、无法构造方向或无法复现时，整个窗口跳过，避免比较不同样本。越界不会裁剪。各窗口的跳过原因保存在 `$D/cases/<suite>/` 下。

## 3. 逐个套件运行并汇总

```bash
"${REPLAY_DIR[@]}" --suite object
"${REPLAY_DIR[@]}" --suite ood
"${REPLAY_DIR[@]}" --suite spatial
"${DIRTEST[@]}" summarize --work-dir "$J" --output-dir "$D"
```

每完成一个窗口就写一份 JSON。可随时用原命令继续，试跑也计入正式结果。加 `--limit 3` 每次最多新处理三个窗口。加 `--retry-skipped` 可在排查后重试跳过的窗口，随后重新汇总。请串行运行。还有待回放的窗口或任一套件没有有效窗口时，汇总会明确报错。

## 4. 验证设计

- `matched` 为原轨迹实际抓起的物体，`alternate` 为计划选中的另一条指令所指的物体。两者来自同一窗口。原采集指令可能指向其中任何一个，也可能都不匹配。
- 使用窗口起始时固定的物体中心和原动作执行五步后的末端位置构造单位方向 `u = unit(goal_start - eef_end)`。使用模拟器真值，测试的是几何监督方向。此步骤不评估网络的语言理解或闭环抓取成功率。
- 在五步 XY 上施加 `delta = 0.05 * unit(J.T @ u)`，按时间展开的 10 维向量整体归一化。Z、旋转和夹爪保持不变。若原计划为 XYZ，自动对三轴使用同样的流程。
- 每个目标分别执行 full、weighted、uniform 和 reverse 共四次。reverse 使用 full 的反方向。两个目标共用一次未修改动作和一次等范数随机修正。所有比较均来自实际回放终点，30 个窗口最多 300 个回放分支。

## 5. 如何读结果

查看 `$D/summary.json` 的 `coverage`、`overall` 和 `by_suite`。先核对有效窗口数和初态数。下列距离均使用原计划的轴，单位为毫米。

| 终端指标 | 含义 |
|---|---|
| gain_mm | 原动作终点到目标的距离减去修正后终点到同一目标的距离，正值为更近 |
| pos% | gain_mm 大于零的窗口比例 |
| rel_mm | 同一动作修正对指定目标的增益减去对另一目标的增益 |
| vs_random | 对指定目标的增益减去随机修正的增益 |
| vs_swapped | 固定评价目标，按该目标修正比按另一目标修正多接近多少。共享的随机分支该值恒为零 |
| cos_mean | 末端相对于原动作终点的实际位移与指向目标方向的平均余弦，零位移不计入余弦 |

优先看 `overall.both_goals.full`。同一窗口的两个目标都满足 gain_mm 和 vs_swapped 大于零才记一次成功。对照 weighted 和 uniform，查看 `overall.alternate.full.paired_comparisons` 中同一批窗口上 full 的平均优势和胜率。若 full 仅有很小的优势，应如实报告。两个目标相对末端几乎同向时，vs_swapped 可能很小。

若想专门看原轨迹抓错、替代指令恰好等于采集指令的窗口，查看 `by_collection_branch.alternate` 和有效数量。这里使用完整指令字符串相等判断。报告按窗口平均，两条目标指令共用一次观测，来自同一初态的多个窗口也不能当作独立轨迹。
