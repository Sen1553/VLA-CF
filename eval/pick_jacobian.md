# 从 LIBERO-CF 回放估计五步动作雅可比矩阵

只需要采集环境、原始 HDF5 和已经合并的偏好索引。沿用原有 MuJoCo 渲染环境。无需启动 π0.5、导出特征或请求 VLM。此流程只生成动作响应矩阵和验证报告，不更新 Scorer、原有偏好对或原始轨迹。

## 1. 同步代码

从 Ubuntu 的仓库根目录执行。先确认 Windows 上已提交并推送更新。旧版 `pick_jacobian_v1.zip` 不包含跨安装方式的兼容修复，更新后不要再解压覆盖。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
grep -n -- '--controller-compatibility' eval/estimate_pick_jacobian.py
```

Windows 本地存档标签为 `pick-before-jacobian-218cc53`。在拥有该提交的仓库，可通过 `git worktree add --detach ../VLA-CF-before-jacobian 218cc53` 将旧代码检出至新目录，保留当前目录。标签和源码压缩包只覆盖 Git 跟踪的内容。

## 2. 设置 Bash 变量

每次打开新终端都先执行这一节。按之前正式训练的目录填写，保留 Spatial10 整任务留出。下面的 `--run-json` 用来核对原训练索引的指纹，独立实验可以省略。若索引已移动，原始 HDF5 仍须能通过 `manifest.json` 中的相对路径访问。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
PREF="$PWD/datasets/libero_cf_pick/hybrid_v3_full/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
J="$RUN/jacobian_xy_r005_seed7_v1"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CAL=(nice -n 10 "$LAB" -u -X faulthandler -m eval.estimate_pick_jacobian)
ls -lh "$LAB" "$PREF/manifest.json" "$RUN/full/run.json"
"${CAL[@]}" --help
```

## 3. 建立固定采样计划

```bash
"${CAL[@]}" plan --work-dir "$J" \
  --preferences-dir "$PREF" --run-json "$RUN/full/run.json" \
  --suites object ood spatial --train-per-suite 40 --validation-per-suite 10 \
  --controller-compatibility panda-mounts \
  --axes xy --phase approach --directions 1 --step-norm 0.05 \
  --xyz-limit 1.0 --seed 7 --atol 1e-5
```

这一步只读数据，不启动模拟器。首次计算源文件 SHA-256 可能需要一些时间。检查终端及 `plan.json` 中的 selected、initial_states、tasks 和 rejected。默认最多 120 个训练窗口、30 个验证窗口，合计 450 个回放分支。若候选不足会报告实际数量，任一选定套件没有可用窗口时会停止。每个计划只建一次，继续已有回放时跳过本节。更换采样参数时为 `J` 指定新目录。

- 按已划分的 train 和 validation 读取 Instruction Swap，按 window_id 去重，在每个套件内轮流选取不同任务、初始状态。test 不能参与回放。训练集和验证集沿用已有 split_group_id 隔离。
- 仅选完整执行的 5 步查询，排除首次闭爪及之后的动作、原窗口内记录到抓取接触的样本和任何会导致单侧 XYZ 越界的扰动。动作序列来自实际执行记录。
- `--phase approach` 排除标为 near 的窗口，`near` 只取该标记，`all` 都允许。旧索引若无 near 标记，approach 不会额外排除这些窗口。
- `--axes xy` 仅扰动和观测 XY，`xyz` 则包含 Z。姿态和夹爪始终保留原值。五步窗口与现有采集协议一致。
- `--directions` 是每窗独立随机方向数 K。正负分支使用相反扰动。每个窗口重放 1+2K 个分支。`--step-norm` 是五步所有选定分量合并后的 L2 范数，单位为原始控制命令。`--xyz-limit` 约束单个平移分量的绝对值，越界的窗口会被排除，不单侧裁剪。
- `--seed` 固定窗口选择和随机方向。`--atol` 是回放历史状态与原动作复现使用的绝对容差。三套件共用 J，脚本会检查控制器配置与控制频率的一致性。
- `--controller-compatibility panda-mounts` 为默认值。Object 使用 `OnTheGroundPanda`，OOD 和 Spatial 使用 `MountedPanda`。跨任务仅允许这两种 OSC_POSE 安装名称不同，控制频率、增益、动作尺度等其他字段仍须一致。`strict` 要求名称也相同。新计划按任务保存完整配置，回放按原任务严格核对，已有 v1 计划仍可继续。能一起拟合并不保证响应完全相同，请按套件检查验证误差。

如果旧版在 `plan` 阶段报 `Incompatible controller or frequency`，尚未写出 `plan.json` 和 `cases/` 时，更新后可直接复用原目录重跑本节。若仍有不兼容，错误信息会显示差异字段和前后值。`--atol` 不参与控制器配置的比较。

## 4. 试跑和分批回放

先检查输入，再试跑三个训练窗口。第二条命令完成后检查是否有 3 个 complete。若出现 skipped，先看具体原因。首条命令不产生仿真结果。

```bash
"${CAL[@]}" replay --work-dir "$J" --split train --validate-only
"${CAL[@]}" replay --work-dir "$J" --split train --suite object --limit 3
```

再逐条运行三个套件。每个命令单独启动进程，每个窗口写一个 `cases/<split>/<suite>/NNNNNN.json`。重启后用原路径再次运行，已完成的窗口自动跳过，试跑计入正式结果。

```bash
"${CAL[@]}" replay --work-dir "$J" --split train --suite object
"${CAL[@]}" replay --work-dir "$J" --split train --suite ood
"${CAL[@]}" replay --work-dir "$J" --split train --suite spatial
```

- 若需进一步控制单次负载，可在任一条命令后加 `--limit 10`，反复执行到 pending 为零或不再显示。这个上限指**本次新处理的窗口数**。不指定 `--suite` 会依次处理所选划分的全部套件。请勿多个进程同时写同一组窗口。
- 复现不一致、控制器不匹配、提前结束等会使整窗跳过。默认保留该记录，排查后加 `--retry-skipped` 可重试，不动已完成的窗口。原始 HDF5 或偏好索引变化会触发校验失败。
- 如仅移动了偏好目录，在 replay 时添加 `--preferences-dir "$PREF"`。内容指纹必须与原计划一致。

## 5. 用训练集拟合

```bash
"${CAL[@]}" fit --work-dir "$J" --ridge 0 --max-condition 1e4
```

每个方向 δ 按时间顺序展开为 [x₁,y₁,…,x₅,y₅]。模拟器从初态执行等待动作和原动作前缀，每个分支独立重置。原始分支用于检查复现，响应取正负分支终点之差的一半，换算为毫米。δ 已包含扰动幅度。

```text
Δp = 1000 × (p_plus − p_minus) / 2
J = argmin Σ ||Δp − Jδ||² + ridge × ||J||²_F
```

`jacobian.npz` 中的 J 为训练样本共享的平均线性响应，XY 下形状为 (2,10)，XYZ 下为 (3,15)，单位是毫米/原始控制命令。它尚未应用 π0.5 输出反归一化的链式法则。另保存 uniform 和 weighted 两种对照矩阵。`fit.json` 保存覆盖率、条件数、秩、中心偏差和数据来源。XY 下要求秩为 10，XYZ 为 15。`--max-condition` 限制原始扰动设计矩阵的条件数。未回放完的计划不能拟合，明确跳过的窗口不参与拟合。

保留已有结果并重拟合时，用 `--model-dir "$J/model_ridge"` 指定新目录，并在 validate 时传入同一个目录。训练案例发生变化时需重新拟合。

## 6. 用独立验证集比较

```bash
"${CAL[@]}" replay --work-dir "$J" --split validation --suite object
"${CAL[@]}" replay --work-dir "$J" --split validation --suite ood
"${CAL[@]}" replay --work-dir "$J" --split validation --suite spatial
"${CAL[@]}" validate --work-dir "$J" --min-motion-mm 0.0001
```

查看终端表格以及 `validation.json` 的 by_suite、overall 和 coverage。每套件的验证次数按完整方向对计，多个方向来自同一个窗口时不能视为独立轨迹。

| 模型 | 对五步响应的假设 |
|---|---|
| uniform | 全部时间步、各轴共用一个增益 |
| weighted | 每个时间步独立增益，轴间不耦合 |
| full | 每步、每个控制轴都可以影响各输出轴 |

优先比较相同验证样本上的方向误差中位数、90 分位角度误差和末端位移向量 RMSE，越低越好。mean_cosine 越接近 1 越好。预测或实测位移不超过 `--min-motion-mm` 时不计方向，仍参与 RMSE。先核对有效方向数和被跳过的窗口，再看 full 是否在三个套件上都能改善两个基线。若中心偏差 median_center_residual_mm 明显偏大，可以在新目录减小扰动幅度复核局部线性假设。这里测的是动作扰动对终点的影响，无法直接推断在线抓取成功率。
