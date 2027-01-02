# CF19 布局增强和干扰物感知梯度对齐

目标是验证同一条指令在物体换位后能否产生随物体移动的修正方向。沿用原有 19 个训练任务、5 个开发任务和 16 个正式测试任务。本轮训练仅访问 19 个任务的 train 窗口。内部 validation 只用于选模和评估，Object02 只用于开发集诊断。

## 1　试验前准备

在 sen1553 项目根目录下执行。每次换终端重新 source。函数定义不会自动启动实验。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
source pick_scorer/cf19_layout.bash
cf19_check
ls -lh "$LJ/jacobian.npz" "$LJ/fit.json" "$CF19_FEAT"
printf '%s\n' "$LROOT" "$CF19_PI"
```

需要保留原始 HDF5、combined_limited 及其来源文件、已有 grid8 特征、完整雅可比校准目录（含 plan 和 train 回放记录）和原 Full、Aligned 权重。检查 LIBERO_CONFIG_PATH 下的配置指向当前仓库。π0.5 位于其他路径时，在 source 前设置 CF19_PI。沿用采集时的渲染后端和 Python 环境。

默认新增文件都在 `outputs/pick_scorer/cf19_v1_e2_l1/layout_xy_v1` 下。变更布局参数时在 source 之前指定新的 `export CF19_LAYOUT_ROOT="$PWD/outputs/pick_scorer/cf19_v1_e2_l1/layout_xy_v2"`。不要将两个实验设为同一个目录。原始 HDF5、原始特征、雅可比文件和已有权重均只读。

## 2　小规模布局审核

```bash
layout_plan pilot
layout_replay pilot --limit 3
layout_summary pilot
```

最多 19 × 5 × 2 = 190 个窗口。每个任务选择至多 5 个合格训练初态，每个初态跨重复轨迹合计最多取 2 个窗口。一个窗口最多保留一组换位，首选失败时尝试其他方案，默认包括首选在内共 3 个备选。前三组只检查运行环境，按任务排序，不能据此判断三个 suite 整体质量。

确认仿真、图像和坐标正常后跑完试验。

如果之前遇到 `original_penetration`，更新代码后可执行下列命令，仅重试已经跳过的窗口。它保留原 plan.json 和已成功的结果，未处理窗口不参与本次重试。新的结果会替换重试窗口的旧记录。不要重新执行 plan。

```bash
layout_replay pilot --retry-skipped --limit 3
layout_summary pilot
```

采集器在预热完成后才开始记录。预热阶段允许物体与静态支撑面复现原始初态自带的短暂穿透，交换后按同一物体、同一预热步核对深度。预热结束后从第 0 步起继续执行 3 mm 穿透限制。失败时查看 Contact 行中的 branch、stage、step、bodies 和 distance_mm。负的 distance_mm 表示接触穿透。常规续跑仍会跳过之前已处理的窗口。

试运行正常后继续。

```bash
layout_replay pilot
layout_summary pilot --preview-per-task 10
```

- `$LROOT/pilot/plan.json` 记录候选来源、分任务入选和预筛原因、校准来源、预计方向分布。
- `$LROOT/pilot/summary.json` 统计 complete、skipped、pending 和各任务覆盖。通过率以已处理窗口为分母。失败备选数可能超过跳过窗口数。每次 summary 重建当前报告。
- `$LROOT/pilot/review.html` 内嵌图片，可单独复制到 Windows 并用浏览器打开。对照两路相机、A/B 指令、物体 ID、方向角、可见像素和物理漂移。方向角以世界坐标系 XY 表示，屏幕左右不一定对应正负 X。
- `$LROOT/pilot/cases/` 每个已处理窗口有 JSON 记录，只有通过的窗口另有 NPZ。中断后重跑 replay 即可。已通过、已跳过都会校验并复用，--limit 仅统计新窗口。同一目录请串行写入。

**进入全量前**确认 pending 为 0，查看每个任务的通过量与拒绝原因，抽查叠放物体的支撑关系和指令是否仍唯一，并核对 direction_stats、accepted_direction_histogram 是否补充稀缺方向。若某个 suite 整体失败，先检查环境和样例。默认原始回放与录像逐像素对齐。大量 original_rgb_mismatch 时应优先排查图像翻转、渲染后端、分辨率和图像库。若确认仅是细微的渲染差异，可在新实验目录重新 plan 并指定 --rgb-mae 1，单位为 uint8 灰度级的平均绝对误差。不要盲目放宽物理检查。

## 3　全量增强

```bash
layout_plan full
layout_replay full --suite object
layout_replay full --suite spatial
layout_replay full --suite ood
layout_summary full
```

默认覆盖所有合格训练初态，每条轨迹最多 2 个窗口，按 8 个方向区间优先补充训练中覆盖不足的目标方向。全量计划重新选取窗口，独立存储，不拼接 pilot。若要改变预算，在 plan 时指定 --inits-per-task、--windows-per-trajectory 1 或 2、--max-alternatives、--min-angle-deg、--seed。默认夹角下限 30°、主相机每个目标至少 16 个可见像素、物体漂移上限 3 mm、末端误差上限 0.01 mm。可通过 --min-visible-pixels、--layout-atol、--atol 调整，后两项用米。可用 `layout_plan pilot --help` 查看。

回放从同一个初态开始，原布局和新布局执行相同的预热、历史和五步动作。对有支撑关系的堆叠物体，整体平移且按支撑面高度调整 Z。排除同类根物体互换、指令绑定变化、抓取或闭爪后窗口、碰撞、支撑异常、遮挡、末端偏离和方向变化不足。接触检查在控制步边界进行，不保证捕获每个仿真子步。无需重新采集策略轨迹或调用 VLM。

## 4　监督与冻结特征

审核全量结果后分别执行。特征导出要求所有计划窗口已处理，至少有一组通过。

```bash
layout_labels
layout_export
ls -lh "$LLABELS" "$LFEAT"
```

标签命令从原始 train 和 validation 中重新计算目标方向和所有合法干扰物方向，保存为独立的 `trainval_xy_rivals.npz`。旧标签和共享 XY 雅可比矩阵不变。新增特征文件 `layout_pi05.hdf5` 只含训练窗口。每组依次含原图配指令 A、原图配指令 B、换位图配指令 A、换位图配指令 B。动作不变，目标与干扰物方向根据各自真实位置和回放末端重算。两个指令在换位前后指向同一物体实例。按原始窗口、实例和文本精确匹配时复用原特征，其余由原冻结 π0.5 编码。中断后重跑 layout_export 从 .partial 已写完的组继续。已完成的标签和特征拒绝覆盖。

## 5　四组消融

|命令中的组名|模型|布局增强|干扰物感知|
|---|---|---|---|
|base|原有 Aligned|关|关|
|A|重训|开|关|
|B|重训|关|开|
|C|重训|开|开|

```bash
layout_eval base
layout_train A
layout_eval A
layout_train B
layout_eval B
layout_train C
layout_eval C
```

A、B、C 分别写入独立目录，均从头训练。用于比较的 base 是原有 Aligned，和它们一样使用偏好及梯度两种监督。训练参数沿用 seed 7、batch 16、30 epochs、patience 8、验证集偏好准确率选模、state-mode none、XY 五步梯度、梯度权重 0.1。训练中断且已有 last.npz 时用例如 `layout_train C --resume`。比较时保持其他配置相同。若已生成 `val_组名.json` 和对应的逐对分数，直接复用同一权重和数据的结果。评估入口会拒绝覆盖已有文件。

每个有效样本用同一个雅可比矩阵将目标和各候选物体方向映射到五步 XY 动作空间。以 $g$ 表示模型的单位动作梯度，$d_i$ 表示指令目标的单位参考方向，$s_i=g^\top d_i$。干扰物集合取任务条件中的其余合法抓取实例，排除容器、目标本身及无效方向。每步只对最严重的相对方向错误加权。

$$
v_i=\max\left(0,\max_{j\ne i}\{\rho(1-d_i^\top d_j)+s_j-s_i\}\right),\quad
\ell_i=(1-s_i)(1+v_i).
$$

无有效干扰物时取 $v_i=0$。不传 --distractor-rho 时沿用绝对余弦损失。开启后默认实验值为 0.5，设为 0 仍会惩罚干扰物得分更高的情况。每次从每个有数据的任务等概率抽取布局组，组内四行共同训练。默认每个更新抽 1 组、增强占对齐损失的 25%，可用 --layout-groups 和 --layout-fraction 调整。保持原偏好对与评分正则，布局样本仅参与梯度对齐，不继承原抓取标签，不参与动作归一化。

$$
\mathcal L=\mathcal L_{\rm pref+reg}+0.1\left[(1-\alpha)\mathcal L_{\rm grad,orig}+\alpha\mathcal L_{\rm grad,layout}\right].
$$

无布局时 $\alpha=0$。验证只使用原有 validation。关注梯度 cosine、alternate、swap_both、own_win 和 mean_gap，同时检查两类偏好准确率有无明显回退。own_win 衡量目标方向相似度严格高于全部有效干扰物的比例，mean_gap 为目标与最强干扰物的余弦差均值。统计按有有效干扰物的唯一 match 计算。

## 6　开发集换位复测

### 只比较原始 Aligned 与 C 的两个训练轮次

在仓库根目录执行。无需 A、B 权重。开发集复测还需要保留原 Full 权重、开发集计划、XY 雅可比矩阵、原始和换位两套 Object02 的 frames、scores 及 plan，以校验缓存来源。复测前无需启动推理服务。

```bash
source pick_scorer/cf19_layout.bash
layout_probe --compare-c --n 5
layout_probe --compare-c --n 50
```

三种权重共用相同初态、指令及动作。控制台打印实际轮次。结果存入 `$LROOT/object02_probe_c/n05` 和 `n50`，均含 `summary.json` 与 `paired.csv`。已有结果目录会被保留。5 个初态是 50 个初态的子集，只用于试运行。换位后重点检查 Butter 和 Tomato Sauce 的 Both、SameSite、NewGain，以及未移动的 Cream Cheese。此处仅检验梯度方向，实际 Following 需另行在线评估。

内部验证集可单独运行，无需依赖换位结果。下列命令共用原验证窗口和带干扰物的方向标签。若前两组已完成，只运行缺少的组。

```bash
layout_eval base
layout_eval C
layout_eval C_last
```

|验证命令中的组名|换位报告中的名称|权重|验证输出文件|
|---|---|---|---|
|base|aligned|原始 Aligned 最佳权重|`val_base.json`|
|C|C_best|`C/best.npz`|`val_C.json`|
|C_last|C_last|`C/last.npz`|`val_C_last.json`|

### 比较完整四组消融

若保留了原 Object02 诊断的原始 frames、scores、plan 和开发集计划，四组训练完成后可复用缓存。

```bash
layout_probe --n 5
layout_probe --n 50
```

分别写入 `$LROOT/object02_probe/n05` 和 `n50`。读取原 `object02_prompt_gradients_v1` 及 `object02_swap_xy_v2`，可通过 --original-dir 和 --swap-dir 覆盖。脚本检查旧实验与新权重来源、四组配置和帧完整性，四个模型共用相同的图像、指令和原动作重新计算梯度，不需要重新仿真。检查 Butter 与 Tomato Sauce 的 Both 是否提高、SameSite 是否下降、NewGain 是否为正，并同时查看未移动的 Cream Cheese。SameSite 降低可能来自梯度退化，需要结合 Both、有效窗口数和余弦值判断。这个检查衡量位置变化响应。最终的 Following 提升还需独立的在线实验。

## 7　强度 3 的开发集在线评估

在 Ubuntu 仓库根目录执行。保留原始 `validation_v1/online` 计划、选择记录、开发集汇总和批次记录，以及原 Aligned 和 C 的 best、last 权重。脚本复用未引导基线和原 Aligned S3，依次加载 C-best 与 C-last。运行前关闭同端口的旧策略服务。沿用 XY、单位范数、强度 3、去噪后半程、每 5 步重规划、首次闭爪停止、无额外步数上限和 seed 7。

```bash
source pick_scorer/cf19_layout.bash
layout_s3 --n 50 --dry-run
layout_s3 --n 5
layout_s3 --n 50
layout_s3 --n 50 --summary-only
```

每个任务使用前 N 个初态，按 5 条一批串行。首次试跑新增 50 条，全量再补 450 条。中断后原命令可续跑，保留已校验的批次以及对应的 rollouts。仅运行一个权重可加 `--only best` 或 `--only last`，再去掉该选项复用已完成的批次并得到联合对比。不要并行执行。该实验不更改正式测试的配置或结果。

结果写入 `$LROOT/online_s3_h0_seed7/reports/n50`，试跑为 `n05`，单权重报告带 `_best` 或 `_last`。查看 `summary.json`、`by_task.csv` 和 `episodes.csv`。其中 success 为 Following。另存 `following.json` 记录逐初态配对的成功增减数量，以及排除 Spatial10 后四个任务的平均 Following，后者只作诊断。主要结果按原开发集的场景宏平均汇报。

## 8　单独试跑 C-last 强度 5

沿用上节的五个开发任务、权重、初态、噪声键、XY 单位范数和首次闭爪停止。保留原开发集和布局 S3 的计划与批次记录。只新增 C-last S5，脚本复用 Baseline、原 Aligned S3 和 C-last S3，并核对模型身份和配对初态。

```bash
source pick_scorer/cf19_layout.bash
layout_s5 --n 5 --dry-run
layout_s5 --n 5
```

每个任务前 5 个初态共新增 25 条。报告写到 `$LROOT/online_s5_h0_seed7/reports/n05`。查看 `following.json` 的 `C_last_s3_h0_to_C_last_s5_h0` 和 `by_task.csv` 的 success、pick、no_pick。仅重新汇总用 `layout_s5 --n 5 --summary-only`。扩至每任务 50 个初态使用 `layout_s5 --n 50`，已完成的 25 条会复用。保持单进程串行运行，中断后重复原命令即可继续。
