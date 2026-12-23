# Spatial10 双碗验证

用同一条测试数据链，回答三个问题。换指令后梯度是否朝向对应的碗，执行五步后末端是否更接近指令目标，在线首抓是否真正抓对。保留原始 Full 第 12 轮和联合训练第 21 轮。两者均为无本体状态的 Scorer。这里不改训练、采集、标注或 π0.5。

## 0. 准备

在 sen1553 上同步本次代码后，从仓库根目录分节运行。若使用补丁且尚未通过 Git 同步，先把 `spatial10_scorer_checks_v1.patch` 传到 Ubuntu 家目录，在仓库内运行 `git apply --check "$HOME/spatial10_scorer_checks_v1.patch" && git apply "$HOME/spatial10_scorer_checks_v1.patch"`。已同步就跳过。

### 终端 B 设置路径

沿用刚才评估时的 `FEAT`，必须是同一份含 test 的特征缓存。若开了新终端且没有这个变量，可用[梯度对齐指南第 1 节](gradient_alignment.md)里的缓存查找命令恢复。当前缓存的 SHA256 前 12 位为 `cbef0553954c`。本次用新的输出目录，已有结果保持不变。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
PY="$PWD/openpi-cf/.venv/bin/python"
V3="$PWD/datasets/libero_cf_pick/hybrid_v3_full"
PREF="$V3/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
J="$RUN/jacobian_xy_r005_seed7_v1"
TEST_LABELS="$J/labels_xy_full_approach_test.npz"
OUT="$RUN/aligned_xy_full_approach_w010_seed7"
A="$RUN/ablation_spatial10_v1"
G="$RUN/spatial10_scorer_checks_v1"
mkdir -p "$G"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ls -lh "$FEAT" "$PREF/manifest.json" "$TEST_LABELS" "$RUN/full/best.npz" "$OUT/best.npz"
ls -lh "$A/xy05.json" "$A/xy05.jsonl" "$A/manifest.json"
"$PY" -m pick_scorer.evaluate --help | grep -- --object-pair
```

第一行 `ls` 的文件均应存在。第二行列出旧回放和阶段表。若缺失，可从之前的 `ablation_spatial10_v1` 原目录复制过来。第 1、2 节均为离线实验，无需启动 π0.5 服务。

## 1. 固定观测和五步原始动作，只换双碗指令

```bash
BOWLS=(--preferences-dir "$PREF" --features "$FEAT" --split test
  --object-pair akita_black_bowl_1 akita_black_bowl_2)
```

原 Full 模型。

```bash
"$PY" -u -m pick_scorer.evaluate "${BOWLS[@]}" \
  --gradient-labels "$TEST_LABELS" --checkpoint "$RUN/full/best.npz" \
  --output "$G/full.json"
```

联合训练模型。

```bash
"$PY" -u -m pick_scorer.evaluate "${BOWLS[@]}" \
  --gradient-labels "$TEST_LABELS" --checkpoint "$OUT/best.npz" \
  --output "$G/aligned.json"
```

- 历史索引中应选出 255/1004 个 Instruction Swap，涉及 20 个初态。偏好准确率使用双碗全部交换对。梯度只统计有效 match，`swap_both` 和分支统计另要求两条标签都有效。无需重新生成测试标签。
- 先比较 `Collection alternate`。这组原轨迹抓错碗，使用采集时真实指令的梯度。`cos` 衡量与该指令雅可比修正方向的一致性，`positive` 是余弦大于零的比例，`prefer_own` 是对指令目标的方向相似度高于另一目标的比例。`Collection matched` 衡量原本抓对的轨迹，`neither` 表示无法归类。
- `swap_both` 要求固定窗口后，两条指令各自的梯度都更偏向自己的目标。它不要求绝对余弦为正，也不测抓取成功。分目标结果可检查模型是否只偏向其中一个碗。仅凭这一个布局，尚不能证明任意布局下的空间关系理解。

## 2. 配对回放

### 2.1 导出联合训练模型的五步动作

```bash
"$PY" -u -m pick_scorer.gradient_diagnostics "${BOWLS[@]}" \
  --checkpoint "$OUT/best.npz" --guidance-axes xy --guidance-steps 5 \
  --step-norm 0.05 --xyz-limit 1.0 --seed 7 \
  --output "$G/diagnostics.json" --replay-output "$G/xy05.jsonl"
```

沿用旧实验的五步 XY 总扰动 L2 范数 0.05。预期导出 254/255，已有 1 个窗口的原始命令超界，保持排除。`gradient_diagnostics` 打印的原始 XYZ 梯度间余弦与第 1 节的目标方向余弦含义不同。回放只改 XY。旧窗口统一标为 `directed_motion`，分析早中期用原来的阶段表。

### 2.2 检查原始数据，先试 5 个窗口

```bash
REPLAY=(nice -n 10 "$LAB" -u -m eval.replay_pick_guidance --preferences-dir "$PREF")
"${REPLAY[@]}" --replay-input "$G/xy05.jsonl" \
  --validate-only --output "$G/checked.json"
```

```bash
"${REPLAY[@]}" --replay-input "$G/xy05.jsonl" \
  --limit 5 --output "$G/pilot5.json"
```

### 2.3 正式回放

试跑 `complete=5` 后执行。每个窗口独立恢复同一个起点，执行原始、匹配指令、替换指令及两条等幅随机控制分支，测量末端变化。一次只运行一个回放进程。

```bash
"${REPLAY[@]}" --replay-input "$G/xy05.jsonl" --output "$G/xy05.json"
```

### 2.4 与旧模型逐窗口比较

```bash
"$LAB" -m eval.compare_pick_replays \
  --baseline "$A/xy05.json" --aligned "$G/xy05.json" \
  --evaluations "$G/full.json" "$G/aligned.json" \
  --output "$G/replay_comparison.json"
```

旧模型回放应同时保留同名 `.jsonl`。如果原报告和计划均丢失，可设 `A="$G/full_replay"`，执行 `mkdir -p "$A"`，按 2.1 改用 `"$RUN/full/best.npz"`、`"$A/diagnostics.json"` 和 `"$A/xy05.jsonl"`，按 2.3 改用 `"$A/xy05.jsonl"`、`"$A/xy05.json"` 重做旧模型。缺少原阶段表时仅输出 all 和 label_valid，不能把它们称为早中期。

| 关注行 | 含义 |
|---|---|
| `alternate label_valid` | 原来抓错、两条梯度标签都可用的同一批窗口。结合第 1 节判断方向改善能否转化为实际运动。 |
| `alternate early_middle` | 按旧阶段表定义的早中期错抓窗口。历史共 80 个窗口、13 个初态，原 Full 相对 XY 增益约 +0.42512 mm。 |
| `alternate all`、`alternate near` | 检查总体效果与临近抓取时的副作用。 |
| `matched` | 检查原来抓对的动作是否受到破坏。 |

相对 XY 进展等于指令目标的平面接近量减去另一个碗的平面接近量。`xy_gain_mm` 再减去原动作的相对进展。同步看对随机、换指令的增益和 `absolute_mm`（目标三维接近量增益），排除仅远离另一只碗造成的表面改善。`aligned_minus_baseline.state_mean_xy_mm` 将每个初态等权，`xy_gain_mm_paired.improved_initial_states` 统计改善的初态数。窗口会重复取自同一轨迹，不能当作独立试验。两套阶段划分可能重叠，不能相加。

## 3. π0.5 在线首抓验证

固定空间任务 ID 9。沿用历史仿真配置，单指令 XY、单位范数、强度 5、10 次去噪中的后 5 次、执行前 5 步、首次闭爪后停用、seed 7。强度 5 是用于复现的速度修正系数，和离线 0.05 的单位不同。两套模型除评分权重外设置保持一致。环境真值仅用于评估。

使用 25–29 号初态，避开已反复观察的 20–24。每个模型分别执行 5 条引导和 5 条无引导，共 20 条仿真轨迹，实际有 5 个配对初态。每组留存 MP4 与逐步日志。首次闭爪后的下一步，两组都清空动作队列并重新规划。

### 3.1 终端 A 只启动一个服务

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
PY="$PWD/openpi-cf/.venv/bin/python"
PI="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
PREF="$PWD/datasets/libero_cf_pick/hybrid_v3_full/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
OUT="$RUN/aligned_xy_full_approach_w010_seed7"
export PYTHONPATH="$PWD:$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

serve_spatial10() {
  "$PY" -u -m pick_scorer.serve_guided \
    --checkpoint-dir "$PI" --checkpoint "$1" --preferences-dir "$PREF" \
    --axes xy --normalization unit --max-time 0.5 --strength 5 \
    --seed 7 --host 127.0.0.1 --port 8001
}
serve_spatial10 "$RUN/full/best.npz"
```

旧权重摘要以 `7af03251` 开头。服务就绪后进入终端 B。

### 3.2 终端 B 沿用第 0 节变量，执行原 Full

```bash
TAG=spatial10_checks_v1
run_spatial10() {
  nice -n 10 "$LAB" -u -m eval.main_cf \
    --args.host 127.0.0.1 --args.port 8001 \
    --args.task_suite_name libero_cf_spatial \
    --args.starting_task_id 9 --args.num_tasks 1 \
    --args.init_state_start "$2" --args.num_trials_per_task 5 \
    --args.guidance_arm paired --args.guidance_stop first_close \
    --args.replan_steps 5 --args.seed 7 \
    --args.expected_modality vision_language --args.low_load \
    --args.model_name "${TAG}_$1"
}
run_spatial10 full 25
```

确认 `valid_pairs=5`、`excluded=0`。若要扩至 25–49 号，在换服务前按顺序另跑 `run_spatial10 full 30`、`35`、`40`、`45`，后续新权重跑同一批初态。相同 TAG 下每个模型的每个初态只跑一次。避免并发或长时间无人看管。

### 3.3 终端 A 切换联合训练权重

在终端 A 按 Ctrl+C 停止原服务，继续在同一终端运行。

```bash
serve_spatial10 "$OUT/best.npz"
```

新权重摘要以 `c831b0c2` 开头。等服务就绪。握手的默认停止标记由客户端覆盖，实际应检查 `run_config.json` 的 `online_settings.guidance_stop` 为 `client_first_close_v1`。

### 3.4 终端 B 执行联合训练模型

```bash
run_spatial10 aligned 25
```

### 3.5 终端 B 汇总三组

```bash
"$LAB" -m eval.compare_online_scorers \
  --full "rollouts/${TAG}_full" --aligned "rollouts/${TAG}_aligned" \
  --full-checkpoint "$RUN/full/best.npz" --aligned-checkpoint "$OUT/best.npz" \
  --output "$G/online_comparison.json"
```

程序核对模型摘要、环境与引导配置、初态、指令、每次查询的噪声键、无引导动作和结果。两次无引导基线相同才合并为一组。若结果不一致，先检查报错所指的初态与日志，保留两个目录，分别用 `"$LAB" eval/summarize_online_guidance.py "rollouts/${TAG}_full"` 及对应的 `aligned` 目录查看。

主指标看三组的正确首抓数和 `full_to_aligned` 下的抓错转抓对、抓对转抓错。`transitions` 单列没抓起转抓对的情况。同时报告没抓起、抓取不明确和按指令完成放置。5 个初态只检查可行性，一次命中就改变 20 个百分点，不据此判断稳定性。保留 `full.json`、`aligned.json`、`replay_comparison.json`、`online_comparison.json` 便于复核。
