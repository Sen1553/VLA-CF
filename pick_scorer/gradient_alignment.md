# 五步动作梯度对齐与偏好联合训练

沿用 hybrid_v3_full 的偏好索引、π0.5 冻结特征和训练集拟合的雅可比矩阵。训练时保持 `--state-mode none`。无需新采集、调用 VLM、重新导出特征或启动仿真器。第一轮在 validation 比较原 Full 和联合训练模型，保留 Spatial10 作为最后阶段的整任务测试。

## 1. 在 Ubuntu 仓库根目录准备路径

先在 Windows 仓库提交并推送本次更新。下列各节在同一个 Bash 终端依次执行。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
LAB="$PWD/libero-cf-3820/bin/python"
PY="$PWD/openpi-cf/.venv/bin/python"
V3="$PWD/datasets/libero_cf_pick/hybrid_v3_full"
PREF="$V3/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
J="$RUN/jacobian_xy_r005_seed7_v1"
FEAT="${FEAT:-$V3/holdout_spatial10.hdf5}"
LABELS="$J/labels_xy_full_approach_trainval.npz"
OUT="$RUN/aligned_xy_full_approach_w010_seed7"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_triton_gemm=false}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ls -lh "$LAB" "$PY" "$PREF/manifest.json" "$J/jacobian.npz" "$RUN/full/best.npz" "$FEAT"
```

若原先用的是其他 Python 环境，`PY` 应指向已安装 JAX、h5py 的 openpi 环境。特征缓存文件名沿用 holdout 文档示例。若无法确认训练时使用的文件，可用下面的可选命令按原来的文件摘要查找。它只读 HDF5 文件头，匹配索引后才检查完整摘要。输出空路径时请确认原缓存所在目录。

```bash
FEAT=$("$PY" - "$RUN/full/run.json" "$V3" "$RUN" <<'PY'
import json, sys
from pathlib import Path
import h5py
from pick_scorer.common import file_sha256
run = json.loads(Path(sys.argv[1]).read_text())
for root in map(Path, sys.argv[2:]):
    for p in root.rglob("*.h*5"):
        if p.suffix not in (".hdf5", ".h5") or not p.is_file():
            continue
        with h5py.File(p, "r") as h:
            if h.attrs.get("preferences_fingerprint") != run["preferences_fingerprint"]:
                continue
        if file_sha256(p) == run["training_cache_sha256"]:
            print(p)
            sys.exit()
sys.exit("Original training feature cache not found under the chosen roots")
PY
)
ls -lh "$FEAT"
```

## 2. 构造独立的梯度标签文件

```bash
"$LAB" -u -m pick_scorer.build_gradient_labels \
  --work-dir "$J" --preferences-dir "$PREF" \
  --splits train validation --method full --phase approach \
  --min-distance-mm 0 --xyz-limit 1.0 --output "$LABELS"
```

生成一次即可。脚本检查 plan、训练回放、拟合结果、索引和 HDF5 的一致性，不修改已有文件。日志中 `valid` 为可做梯度监督的 match 数，每个划分都应有有效标签。原始训练用的全部偏好对仍参与排序。每个窗口可对应多个 match，每个 match 是一个窗口和一条具体评价指令的组合。全量标签覆盖这些划分中进入偏好对的全部 match，原校准抽样数不限制标签数。

- 取观测 t 的目标物体中心和原始五步动作执行完的末端位置。每个 match 用自己的 `scoring_object_id` 和自己的轨迹。在 Instruction Swap 中，两边共用动作，各自指向不同的目标。在 Cross Trajectory 中，两边共用指令，各自取对应场景的位置和动作。
- 先在所选轴上计算 `u = unit(goal[t] - eef[t+5])`，再计算 `d = unit(J.T @ u)`。XY 下把方向按时间顺序重排为 5×2。标签与原始控制器动作处于同一坐标系，无需再次除以动作标准差，也不乘回放半径 0.05。几何信息只用于离线监督。
- 两侧都鼓励提高分数的动作梯度朝向该侧指令的目标。负例的当前分数应更低，但其目标方向不取反。构造时不使用未来图像作为网络输入。
- `directions`、`valid`、`skip_reasons`、`match_ids`、`window_ids`、`scoring_object_ids`、`splits`、`actions` 和 `metadata_json` 一同写入 NPZ。无效行的零向量仅用于占位。训练检查标签与缓存里的原始动作、指令目标和窗口是否匹配。

| 参数 | 用途 |
|---|---|
| `--method full` | 选用完整 J。消融时改为 `weighted` 或 `uniform`，更换标签文件和训练目录。 |
| `--phase approach` | 默认屏蔽标为 near 的窗口。也支持 `near`、`all`。优先用同窗 Swap 的标记，只有跨轨迹比较时使用其配对标记推断。 |
| `--min-distance-mm 0` | 屏蔽终点到目标距离不超过该值的标签，默认只排除零距离。 |
| `--xyz-limit` | 原始 XYZ 命令单分量上限，默认继承校准计划。任何阶段都会排除已闭爪、窗内有抓取接触、动作超界或零投影的标签。 |
| `--work-dir`、`--model-dir` | 使用校准计划的轴与五步时域。若当时把 fit 放在另一目录，显式指定 `--model-dir`。使用 XYZ 需提供 XYZ 校准计划及模型。 |

## 3. 对原 Full 做梯度评估

```bash
COMMON=(--preferences-dir "$PREF" --features "$FEAT" --gradient-labels "$LABELS")
"$PY" -u -m pick_scorer.evaluate "${COMMON[@]}" \
  --checkpoint "$RUN/full/best.npz" --split validation \
  --output "$J/baseline_validation_xy_full.json"
```

若评估文件已存在，可以直接读取，或指定新的输出文件。普通评估与 `--ablate-actions` 保持原用法。屏蔽动作时省略梯度标签。

## 4. 联合训练

第一轮保持原 Full 的随机种子、网络、采样、优化器和选模方式，重新初始化评分头。仅增加梯度项。0.1 是待验证的起始权重。首次 JAX 编译可能较慢，混合二阶导数也增加了显存需求。

```bash
TRAIN=("${COMMON[@]}" --action-mode full --state-mode none \
  --gradient-weight 0.1 --gradient-eps 1e-6 --selection preference \
  --batch-size 16 --learning-rate 1e-4 --patience 8 --seed 7)
"$PY" -u -m pick_scorer.train "${TRAIN[@]}" --epochs 30 --output-dir "$OUT"
```

可选的小规模连通性检查，在正式训练前改用独立目录。

```bash
"$PY" -u -m pick_scorer.train "${TRAIN[@]}" --epochs 1 --steps-per-epoch 2 --output-dir "${OUT}_smoke"
```

发生中断并且已完成至少一个 epoch 时，对原训练命令追加 `--resume`。它只恢复本次训练的 `last.npz`，会检查标签文件、训练特征和超参数。原偏好训练的 checkpoint 适合评估基线。更改标签、权重、批大小或选模方式时请用新目录。若显存不足，可将批大小调为 8，并为可比性同步调整对照实验。默认步数按每轮训练对数除以批大小向上取整。

### 目标函数

```text
g_i = ∂S(O_i, L_i, A_i) / ∂A_i    取校准轴并在五步上统一归一化
L_pref = mean(w_pair * softplus(S_neg - S_pos)) + score_penalty * mean(S²)
L_grad = sum(mask_i * w_pair(i) * (1 - cosine(g_i, d_i))) / max(1, sum(mask_i))
L_total = L_pref + gradient_weight * L_grad
```

原有的偏好置信度取两侧较低的权重。梯度项沿用该权重，分母为有效样本侧数。只有偏好损失保留所有样本。每侧单独求分数对原始动作的导数，保留模型内部标准化的链式法则，外层再对评分头参数求导。没有有效标签的 batch 仍可做偏好训练。

| 参数 | 用途 |
|---|---|
| `--gradient-labels`、`--gradient-weight` | 同时提供 NPZ 与正权重可开启联合训练。省略两者时权重为 0，沿用旧训练路径。 |
| `--gradient-eps 1e-6` | 计算余弦时对五步动作梯度的联合 L2 范数设置下限，评估默认读取 checkpoint 的值。 |
| `--selection preference` | 原选模方式。验证集平衡准确率优先，平分时优先更低的平衡偏好损失。 |
| `--selection joint` | 可选。最小化验证集 `val_bal_loss + gradient_weight × (1 − mean_cosine)`。验证集余弦按有效 match 等权计算，和训练的抽样权重不同。 |

## 5. 在相同验证数据上对比

```bash
"$PY" -u -m pick_scorer.evaluate "${COMMON[@]}" \
  --checkpoint "$OUT/best.npz" --split validation \
  --output "$OUT/validation_xy_full.json"
```

每次评估打印偏好准确率以及 Gradient 一行。对比这两份 JSON 的 `metrics.gradient_alignment`。每个有效 match 只统计一次。

- `overall.mean_cosine` 是全体有效 match 的梯度与物理标签方向的一致度。重点比较 `by_role.alternate.mean_cosine`，它衡量原动作与当前评价指令不匹配时的纠偏方向。
- `instruction_swap.both_prefer_own_fraction` 对应终端的 `swap_both`。同一观测和动作下，两条指令各自的梯度都与自身目标的标签更加相似才算通过。只有两侧标签都有效才纳入分母。结合 `mean_margin` 和 `by_task` 查看近似同向的影响。
- 同时看两类偏好准确率。若方向改善但排序大幅下降，在验证集上降低权重再比较。不要直接比较联合训练总损失与旧模型的偏好损失。训练记录在 `history.jsonl` 中分开保存 `train_preference_loss`、`train_gradient_loss`、`train_gradient_count` 及验证指标。
- 这些指标评估单个五步窗口。实际抓取纠偏还需单独做回放和闭环验证。

## 6. 定好参数后再评估留出的 Spatial10

确认缓存包含 test 后再执行。如果训练时只导出了 train 和 validation，将下面的 `--features` 改为同一编码器导出的 test 缓存。测试标签单独保存，不参与训练和早停。

```bash
TEST_LABELS="$J/labels_xy_full_approach_test.npz"
"$LAB" -u -m pick_scorer.build_gradient_labels \
  --work-dir "$J" --preferences-dir "$PREF" --method full --phase approach \
  --splits test --output "$TEST_LABELS"
TEST=(--preferences-dir "$PREF" --features "$FEAT" --gradient-labels "$TEST_LABELS" --split test)
"$PY" -u -m pick_scorer.evaluate "${TEST[@]}" \
  --checkpoint "$RUN/full/best.npz" --output "$J/baseline_test_xy_full.json"
"$PY" -u -m pick_scorer.evaluate "${TEST[@]}" \
  --checkpoint "$OUT/best.npz" --output "$OUT/test_xy_full.json"
```
