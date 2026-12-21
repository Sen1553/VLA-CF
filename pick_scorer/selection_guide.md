# Object04 从目标选择窗口到在线引导

在线每次只给一条指令，直接使用这条指令的评分梯度。训练时仍保留两类偏好对。实验中可在同一初态、同一采样噪声下分别执行 salad 与 BBQ 指令，检验抓取对象是否随指令切换。下面使用 Linux Bash，工作目录为 VLA-CF 仓库根目录。所有输出使用新路径。

**已有可用的 Scorer 时可直接从第 4 步开始。** 若已使用支持 `guidance_factory` 的同一版 OpenPI 导出特征并训练了动作评分头，切换为单指令引导无需重建索引、导出特征或重新训练。

## 1. 重建偏好索引

在 LIBERO-CF 采集环境运行。原始轨迹不需要重采。

```bash
python eval/build_pick_preferences.py \
  --args.hdf5_path datasets/libero_cf_pick/object04_whole_complete.hdf5 \
  --args.output_dir datasets/libero_cf_pick/object04_selection_preferences
```

默认使用 v2 接近趋势标注。先查看 `report.json` 的 `supervision`、`abstention_reasons`、`pairing.split_counts` 和 `warnings`。确认两个目标都有训练正例，抽查首次闭爪前的弱标签和重试窗口。验证集若只有一种实际行为，离线验证无法检验跨轨迹排序。可在已分配的初态上补重复，保留原有划分，避免根据测试结果调参。详见[筛选和配对规则](../eval/build_pick_preferences.md)。

```bash
python eval/visualize_pick_windows.py --preferences-dir datasets/libero_cf_pick/object04_selection_preferences
```

## 2. 导出特征和训练

在 openpi 环境下先确认导入当前仓库的 OpenPI。此次 `pi0.py` 新增了可选采样回调，模型源码指纹随之改变。旧缓存与旧头仍可配合原索引做离线评估，新索引和在线引导需要用同步后的源码重新导出特征、训练。

```bash
export PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
PREF=datasets/libero_cf_pick/object04_selection_preferences
FEAT=datasets/libero_cf_pick/object04_selection_features.hdf5
RUN=outputs/pick_scorer/object04_selection_none
PI=/home/sen/.cache/openpi/openpi-assets/checkpoints/pi05_libero

python -m pick_scorer.export_features --preferences-dir "$PREF" \
  --checkpoint-dir "$PI" --config-name pi05_libero --output "$FEAT"
python -m pick_scorer.train --preferences-dir "$PREF" --features "$FEAT" \
  --state-mode none --seed 7 --output-dir "$RUN"
python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
  --checkpoint "$RUN/best.npz" --split validation --output "$RUN/normal.json"
python -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
  --checkpoint "$RUN/best.npz" --split validation --ablate-actions --output "$RUN/masked.json"
python -m pick_scorer.compare --full "$RUN/normal.json" --ablated "$RUN/masked.json"
```

这里的 `--state-mode none` 关闭 Scorer 的本体分支。策略仍按原接口接收状态。保留两种偏好对和原 Bradley–Terry 损失。默认只使用 `directed_motion` 窗口，无阶段采样配额。旧四阶段方案可用 `--args.label_mode legacy` 复现。检查 `run.json` 的 `validation_warnings`。如果要做纯视觉语言对照，可在新的训练目录用 `--state-mode none --action-mode none` 重新训练。

## 3. 检查动作梯度

按[梯度诊断与仿真回放指南](../eval/pick_guidance_validation.md)运行 `pick_scorer.gradient_diagnostics` 和 `eval.replay_pick_guidance`。同一窗口的两条评价指令独立求导，各自与原动作和等范数随机扰动比较。重点看原本抓错时，按照原始采集指令引导能否使机械臂更加接近所要求的物体。这个离线诊断可选。

## 4. 启动 π0.5 在线服务

直接启用单指令引导可用以下命令。做对照时，分别以 `STRENGTH=0` 和 `STRENGTH=0.1` 启动服务，在每个服务运行时执行一次第 5 步。0.1 是待验证的试验值。

```bash
export PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
RUN=outputs/pick_scorer/object04_selection_none
PI=/home/sen/.cache/openpi/openpi-assets/checkpoints/pi05_libero
STRENGTH=0.1
python -m pick_scorer.serve_guided \
  --checkpoint-dir "$PI" --checkpoint "$RUN/best.npz" \
  --strength "$STRENGTH" --max-time 0.5 --seed 7 --port 8001
```

服务要求 5 步动作评分头和 10 步 JAX π0.5 LIBERO 策略。在线输入仅需策略原有的图像、腕部图像、状态和当前 prompt，物体数不限。服务复用这条指令的视觉语言前缀，无需另一条指令或场景物体清单。可选的 `--preferences-dir` 只校验训练索引指纹，`--scene-id` 可限制配对采集的场景。基线走原始 `policy.infer`。普通 OpenPI 服务默认不启用引导。

每个启用引导的去噪步先估计干净动作 `x̂₀ = xₜ − t · stop_gradient(vₜ)`，通过策略的动作反归一化映射得到原始控制量。Scorer 直接计算 `∇ₐ S(O, L, A)`，其中 L 是当前指令。按链式法则将梯度映射回策略坐标，默认保留前 5 步 XY，整体做单位 L2 归一化后乘引导强度。范数不超过 `1e-8` 时不修正。OpenPI 从 t=1 积分到 0，步长为负，所以从速度场中减去该修正量。

默认在每次查询的后半段去噪中施加引导。`--max-time` 指 flow 时间，和轨迹的第几步无关。后续去噪仍可能间接改变其他分量。旧的 XYZ 截断方式可显式传入 `--axes xyz --normalization capped`。下面的采集实验只保留抓取片段，完整抓放请使用[在线配对验证](../eval/online_pick_guidance.md)，由客户端根据夹爪和末端信号停用引导。

## 5. 在验证初态采集单指令或多指令结果

在另一个 LIBERO-CF 采集环境终端运行。按当前服务的强度设置 `ARM`，基线用 `baseline`，非零强度用 `guided`。示例只请求 salad，每个验证初态重复两次。若要同时检查另一条指令，在两组实验中都把循环改成 `for ITEM in salad_dressing bbq_sauce`。每次推理都只收到一条指令。

```bash
ARM=guided
PREF=datasets/libero_cf_pick/object04_selection_preferences
OUT=datasets/libero_cf_pick/object04_online
mapfile -t IDS < <(python - "$PREF/episodes.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    print(*sorted({r["init_state_id"] for r in map(json.loads, f) if r["split"] == "validation"}), sep="\n")
PY
)
(
  set -e
  [[ -n "${IDS[0]:-}" ]] || { echo "No validation IDs" >&2; exit 1; }
  for ITEM in salad_dressing
  do
    python eval/collect_pick_data.py --args.host 127.0.0.1 --args.port 8001 \
      --args.task_ids 3 --args.init_state_ids "${IDS[@]}" --args.repeats_per_init 2 \
      --args.seed 7 --args.replan_steps 5 --args.stop_on_error \
      --args.requested_object_id "${ITEM}_1" \
      --args.prompt_override "pick up the ${ITEM//_/ } and place it in the basket" \
      --args.output_path "$OUT/${ARM}_${ITEM}.hdf5"
  done
)
```

专用服务启用 `per_query_v1`。采集端由 `split_group_id`、重复编号、查询起始步计算 `guidance_query_key`，服务端再混入固定种子。指令、引导强度、采集顺序、前一条轨迹的长度都不参与生成噪声。该键写入 HDF5 查询属性，不进入模型。普通服务的采集接口保持原样。

## 6. 汇总在线结果

单指令实验只需各提供一个文件。

```bash
python -m eval.compare_pick_guidance \
  --baseline "$OUT/baseline_salad_dressing.hdf5" \
  --guided "$OUT/guided_salad_dressing.hdf5" \
  --output "$OUT/salad_results.json"
```

重点看 `correct_pick_rate`、`wrong_object_rate` 和 `no_pick_rate` 的变化。两个或更多目标可一次汇总，每个目标在每组提供一份文件。

```bash
python -m eval.compare_pick_guidance \
  --baseline "$OUT/baseline_salad_dressing.hdf5" "$OUT/baseline_bbq_sauce.hdf5" \
  --guided "$OUT/guided_salad_dressing.hdf5" "$OUT/guided_bbq_sauce.hdf5" \
  --output "$OUT/paired_results.json"
```

双指令可额外查看 `both_correct_rate`，即初态和重复编号相同、两条指令都抓对的比例。三个及以上目标对应 `all_correct_rate`。结合 `by_target` 检查收益是否局限于一种物体。`delta_pp` 表示引导减去基线的百分点。重复次数和初态数要分开报告。结果只覆盖首次稳定抓取，无法据此推断放置成功率。
