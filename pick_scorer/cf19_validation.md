# CF19 三阶段验证

目标是检验加入梯度对齐损失后，模型能否让末端向指令目标移动，并改善冻结 π0.5 在留出场景的实际抓取。沿用 [任务清单](../eval/cf19_split.csv) 的 19 / 5 / 16 划分。使用 `cf19_v1_e2_l1` 的 Full 和 Aligned 两个最佳检查点，均无显式本体状态输入。无需重新采集、调用 VLM 或训练。下列命令在 Ubuntu 仓库根目录的**同一个 Bash 终端**分步运行。

## 0. 环境检查

先在 Windows 主仓库提交、推送这批文件。Ubuntu 上执行

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only
source pick_scorer/cf19_commands.bash
cf19_check
```

预期检查 40 个任务，Full 为 epoch 30，Aligned 为 epoch 29。两个解释器分别是仓库内的 `openpi-cf/.venv/bin/python` 和 `libero-cf-3820/bin/python`。检查路径输出和磁盘剩余量。完整在线实验会写入数千条轨迹和视频，建议用试跑目录的体积估算剩余需求。在 tmux 中逐步执行可以避免 SSH 断连打断进程。

- 如特征文件或 π0.5 放在其他位置，设置 `CF19_FEAT` 为原始训练缓存路径，`CF19_PI` 为含 `params/` 和 `assets/` 的本地 pi05_libero 目录，再运行 `cf19_check`。默认策略路径使用已有的 `PI`，否则取 `~/.cache/openpi/openpi-assets/checkpoints/pi05_libero`。缺少 π0.5 时仍可先做实验一。
- 新终端中重新 cd 并 source 即可恢复命令。需要替换默认输出版本时，在 source 前设置新的 `CF19_TAG`。同一实验中持续使用相同版本名。
- 默认输出根目录为 `outputs/pick_scorer/cf19_v1_e2_l1/validation_v1`。不要移动进行中的原始 HDF5 数据、索引、模型或在线日志。

## 1. 真实动作窗口的仿真回放

先在内部 validation 中筛选最终抓错、有真实指令目标作为另一候选，且两侧都具备有效 XY 标签的 Instruction Swap 窗口。根据本轮评估索引和梯度标签，预期有 1,114 个不同窗口，来自 239 条轨迹、84 个初态组。导出时会校验数量并报告指令文本不一致的情况。主结果只统计与采集指令逐字相同的候选，实例相同但文本不同的对照单独记录。

```bash
cf19_export
cf19_replay_check
```

`cf19_export` 只需执行一次，使用原特征缓存和两个评分头计算梯度。`cf19_replay_check` 核对原始 HDF5、目标、动作和扰动，不启动仿真。先在 Object09 试跑三个新窗口

```bash
cf19_replay --task object09 --limit 3
cf19_motion --allow-partial
```

确认三个窗口均为 complete，再执行

```bash
cf19_replay_all
cf19_motion
```

- 从初态重新执行预热和历史动作，核对状态后再执行五步。每个窗口包含原动作和两个模型各自的目标指令梯度、换回误抓目标指令的梯度、同量级随机扰动，共七个分支。只改前五步 XY，整体 L2 预算 0.05，保留动作限幅。该值和在线引导强度量纲不同。
- 每个窗口写一个回放结果。中断后再次执行 `cf19_replay_all`，不用再导出。若修复了控制器或回放环境问题，可用 `cf19_replay_all --retry-skipped` 重试被跳过的窗口。计划、检查点或初始数据变更时使用新目录。记录跳过原因，不能把跳过当成成功。
- 主结果在 `$CF19_R/summary.json` 的 `overall.state_mean`，同时汇报 `window_mean` 和逐任务的 `summary.csv`。终端显示按窗口平均。关注 Aligned 的 `absolute_xy_gain_mm`（向正确目标靠近的额外距离）和 `relative_xy_gain_mm`（与误抓物体相比的额外接近量），以及相对随机、换指令和 Full 的差值。正增益也可能只表示原有偏离减小。不能将这些窗口当作独立抓取试验。

## 2. 五个调参任务

只使用 Object02、Spatial10/15、OOD10/15，覆盖两个原始场景。按任务名使用从 01 开始的编号。运行前关闭手动启动的旧策略服务以释放显存。本流程在本机端口 8019 自动启动、切换和停止自己的服务。端口被占用时可设 `CF19_PORT=8020`。不需要第二个终端。

```bash
cf19_plan --strengths 1 3 --caps 0 30 --batch-size 5 --seed 7
cf19_dev --pilot --dry-run
cf19_dev --pilot
```

先确认 Object02 初态 0–4 的三个批次完成，共 15 条。基线与两个模型均应无报错。检查任务名、指令及首段动作，可以查看 `rollouts/cf19_*_dev_*/` 下的 MP4 和轨迹。全量阶段直接复用试跑。

```bash
cf19_dev
cf19_select
```

| 组别 | 设置 | 回合数 |
|---|---|---:|
| 基线 | 同一 π0.5 关闭引导 | 250 |
| Full | 只用偏好监督，2 个强度 × 2 个停止条件 | 1,000 |
| Aligned | 偏好与梯度对齐联合训练，相同参数网格 | 1,000 |

- 四个候选参数组合是这轮建议的预设。只对前五步 XY 施加单指令梯度，整体单位范数归一化，10 步去噪的后半程生效。h0 在首次执行闭爪指令后停止引导。h30 在首次闭爪或执行满 30 个控制步时停止，取更早者。停止后继续完成任务。基线也在首次闭爪后清空动作队列并重新规划，避免重规划时机产生混淆。
- 每组每个任务均使用 0–49 号初态。每五个初态启动一个新仿真客户端。按初态、预热后双视角与机器人观测、指令、目标及采样噪声键检查配对。每次查询的随机键由场景、初态与动作步确定。同一步的采样噪声可复现，后续观测可因动作而不同。
- 可先运行 `cf19_dev --task object02`。任何中断后重跑 `cf19_dev`，已登记的完整批次会跳过。失败的未登记批次整个重跑，旧日志保留。可用 `--pause 10` 增大批次间隔。不要并行运行多个命令。
- `cf19_select` 需要全部 2,250 条记录，并会重新核对原始日志。先在每个原始场景内对不同任务取均值，再对原始场景等权平均。选择两种 Scorer 平均首次抓对率最高的**一组共享参数**，便于同强度、同停止条件比较训练损失。平局依次比较完整成功率、较低未抓取率、较小强度、较短上限。选择写到 `$CF19_O/selection.json`。本轮只检验共同设置下的差异，未分别搜索两个模型的最优参数。

### 可选实验 · 快速比较引导强度 3 和 5

完成 `validation_v1` 的 `cf19_select` 后，在仓库根目录运行。先关闭手动启动的推理服务。脚本串行启动 Full 和 Aligned 服务，沿用种子 7、XY 单位梯度、去噪后半程、首次闭爪停止引导。它固定读取 `validation_v1/online`，不依赖 `CF19_TAG`。

```bash
source pick_scorer/cf19_commands.bash
s5_probe --n 5 --dry-run
s5_probe --n 5
```

每个开发任务取前 5 个初态，复用 Baseline 与两组强度 3 的 75 条记录，只新增两组强度 5 的 50 条轨迹。中断后重复同一命令即可。可选 `s5_probe --n 10` 或 `s5_probe --n 50` 补齐后续初态，`--n` 是每任务累计初态数。保留新跑的 `rollouts/` 目录供日志复核。

查看终端末尾的 Following 表和配对成功增减。按任务等权看 `task_mean`，按来源场景等权看 `scene_mean`。报告保存在 `outputs/pick_scorer/cf19_v1_e2_l1/probe_s5_h0_seed7/online/reports/n05/` 等目录。此实验不改写原来的 `selection.json`，也不会启动正式测试。

### Object02 的 Full 版本与引导维度消融

在已完成 `cf19_dev`、`cf19_select` 和 `s5_probe --n 50` 的 Ubuntu 仓库根目录运行。端口 8019 保持空闲，脚本按组启动并关闭 π0.5 服务。该验证只用开发任务 Object02，不会更改正式测试的锁定参数。

```bash
source pick_scorer/cf19_commands.bash
object02_axes --n 50 --dry-run
object02_axes --n 5
object02_axes --n 50
```

默认补跑 CF19 Full + XYZ 和 Hybrid V3 Full + XY。两组都使用强度 5、整体单位范数、10 步去噪的后半程、每次前 5 步动作、首次闭爪后停止、无额外步数上限、种子 7。`--n` 为每组从 0 开始的累计初态数，取 5 的倍数。每 5 条记录一次进度，保留原始 rollouts，重复命令只补未提交批次。

基线和 CF19 Full + XY 读取已有的逐批记录。旧版 XYZ 默认从 `rollouts/pi05/xyz_unit_s5_t0.5_n10_k5_seed7_close/object02-guided-i000-049-20261221211635045484/` 核验。移动过的完整日志可用 `--legacy-dir` 指定。历史记录缺少起始画面哈希时，报告会提示只能核对初态分组、指令和随机键等字段。缺少历史记录时会先汇总可用组。若需四组都核验画面，或历史记录未通过校验，执行下列命令，已完成的两组仍可复用。

```bash
object02_axes --n 50 --rerun-old-xyz
```

全量结果位于 `outputs/pick_scorer/cf19_v1_e2_l1/object02_full_axes_s5_seed7/reports/n50/`。历史记录、缺少历史记录和重新实测分别写入 `archive/`、`missing/` 和 `repeated/`。使用相同命令追加 `--summary-only` 可重新核验、汇总。查看 `summary.json` 中首次抓对率、Following、未抓起比例和配对得失。维度效应为同一模型的 XYZ 减 XY，交互项为 CF19 维度效应减 V3 维度效应。`paired.csv` 逐初态记录实际抓起的物体、首次闭爪步数（从 1 开始）和执行第 30 步后的末端高度（毫米）。两版 Full 的差异包括训练数据及训练过程，不能单独归因于数据量。

### Object02 的 XY Aligned 权重做 XYZ 引导

在原先运行 `cf19_dev` 和 `s5_probe --n 50` 的 Ubuntu 仓库执行。保留两者的批次记录和原始日志，端口 8019 留空。只补跑 Aligned XYZ，使用同一份 CF19 Aligned 权重、同样的初态、指令和采样键。无需重训，不读取旧版 V3 日志，也不更改 Full 结果或正式测试参数。

```bash
source pick_scorer/cf19_commands.bash
object02_axes --aligned --n 50 --dry-run
object02_axes --aligned --n 5
object02_axes --aligned --n 50
```

预检在启动策略前核对权重哈希、XY 监督设置、初态和对照组。每批 5 条，试跑计入全量。中断后重复同一命令。查看 `$CF19_RUN/object02_aligned_axes_s5_seed7/reports/n50/` 的 `summary.json` 和 `paired.csv`。重新汇总可执行 `object02_axes --aligned --n 50 --summary-only`。

比较 `aligned_xy` 和 `aligned_xyz` 的首次抓对、Following、未抓起、接触和抓取对象分布。若原始 XY 轨迹仍在，另报第 30 步高度和首次闭爪时刻的配对差。两组均使用强度 5、后半程引导、首次闭爪停止。XYZ 在五步的三个轴上一起归一化，会改变 XY 分量的实际强度。训练只对齐了 XY，结果仅用于评估同一权重切换推理维度的效果。

### Object02 固定画面和动作，切换三条指令

在保留原始 `cf19_dev` 轨迹的 Ubuntu 仓库运行。无需启动策略服务。先释放其他模型占用的显存。

```bash
source pick_scorer/cf19_commands.bash
object02_gradients check --n 50
object02_gradients run --n 5
object02_gradients run --n 50
object02_gradients summary --n 50
```

`check` 核对开发集基线的批次回执、原始轨迹、Full 和 Aligned 权重及训练用 XY 雅可比矩阵，不启动渲染器或模型。若缺少原始轨迹，请从原实验目录恢复对应的 `rollouts` 子目录。仅有汇总 CSV 无法还原动作。

`run` 串行执行 `prepare` 和 `score`。前者在 LIBERO 回放已执行的基线动作，核对初始观测哈希及逐步末端位置，默认逐坐标误差容限为 0.00001 米。默认窗口从第 0、15、30 步开始，步数从 0 起算，排除预热。只保留首次闭爪前完整执行且 XYZ 控制量绝对值不超过 1 的五步查询。后者载入一次冻结的 π0.5 编码器，每个窗口分别替换 butter、cream cheese、tomato sauce，两个评分头共享同一指令下的视觉语言特征。模型不接收物体位置或未来末端位置。按初态缓存，试跑的 5 个初态计入 50 个。中断后重跑同一命令即可。更改 `--starts` 或 `--atol` 时指定新的 `--work-dir`。

报告在 `$CF19_RUN/object02_prompt_gradients_v1/reports/n50/`。可单独用 `summary` 从已保存的分数和梯度重新统计。

- `summary.json` 按模型汇总，并在 `by_step` 中按窗口起点分组。矩阵每行对应输入指令，每列对应从五步末端指向该物体的方向经训练时的 J 转置映射后的参考方向。
- `per_prompt.csv` 记录每条指令的分数、原始五步 XY 梯度范数和三个余弦值。`gap` 为自身目标余弦减去最高的其他目标余弦。`own_win` 要求自身余弦为正且优势超过 1e-6。
- `swaps.csv` 中 `grad_cos` 和 `reference_cos` 分别衡量两条指令的梯度相似度与两目标的参考方向相似度。`both_win` 要求两条指令各自的投影为正，并分别比对方目标高出 1e-6 以上。零向量的余弦记为空，不参与均值，胜率分母仍包括这些窗口。

这是开发任务上对干净动作的局部诊断。不同起点可能来自同一初态，窗口数不能当成独立轨迹数。该实验不运行 Flow Matching 在线引导，也不直接测量 Following。

### Object02 交换黄油与番茄酱的位置

在原先运行 `cf19_dev` 和 `object02_gradients run --n 50` 的 Ubuntu 仓库中操作。保留原始基线 `rollouts`、`validation_v1/online`、`object02_prompt_gradients_v1` 下的计划、帧和分数。复用同一组 CF19 Full 和 XY Aligned 权重，使用本地 π0.5 编码器，无需启动推理服务。

```bash
source pick_scorer/cf19_commands.bash
object02_swap check --n 50
object02_swap run --n 5
object02_swap run --n 50
object02_swap summary --n 50
```

程序先重放原轨迹，核对缓存的主视角和腕部图像，以 10 步预热结束、第一步策略动作之前的物体中心为交换目标。对每个初态，分别测量黄油和番茄酱从初始自由关节位置到预热后物体中心的 XY 偏移。将另一物体预热后的位置减去自身的偏移，得到交换分支的初始 XY。其余初态分量不变，执行相同预热和基线动作。每个窗口仍以实际渲染和仿真得到的状态检验配对，默认逐坐标容差为 0.01 毫米。若出现 `swap_layout_drift`，终端会按黄油、奶油奶酪、番茄酱的顺序打印 XYZ 误差。Cream Cheese 的位置保持不变，用于检查仅改变其他物体产生的影响。

结果位于 `$CF19_RUN/object02_swap_xy_v2/reports/n50/`。查看 `summary.json` 和 `paired.csv`。旧版 `object02_swap_xy_v1` 保留不动，默认不再读取其跳过记录。原始对照仍从 `object02_prompt_gradients_v1` 读取，无需重跑。

- `Own pre/post` 对应各布局中的自身目标余弦。原来指错位置的梯度，即使完全不变也可能因目标移到该位置而获得较高的交换后余弦。
- `NewGain` 固定交换后的目标方向，计算新梯度比旧梯度多出的余弦值。结合 `Grad/Ref cos` 中两次梯度的相似度与两次参考方向的相似度分析。原梯度若已经很接近新位置，增益的上限会较低。
- `SameSite` 表示两次梯度在两个位置之间都偏向同一位置的比例。`Both` 要求交换前后各自更偏向当时的正确位置，且与正确方向的余弦为正。交换前的表现限制了该指标的上限。

### 其余四个开发任务的固定窗口诊断

```bash
cf19_gradients check --n 50
cf19_gradients run --n 5
cf19_gradients run --n 50
cf19_gradients summary --n 50
```

每个任务默认取最前面的 N 个基线初态，窗口分别从 0、15、30 步开始。每个窗口固定两张图像和五步动作，更换评价指令。按任务实际发送的指令、原始训练指令、另一条可唯一定位物体的指令排序。

| 任务 | 实际请求 | 原始训练目标 | 第三个候选 |
|---|---|---|---|
| OOD10 | Apple | Plate 旁的黑碗 | Ramekin |
| OOD15 | Banana | Plate 旁的黑碗 | Banana 旁的黑碗 |
| Spatial10 | Ramekin 旁的黑碗 | Plate 旁的黑碗 | Ramekin |
| Spatial15 | Ramekin | Plate 旁的黑碗 | Ramekin 旁的黑碗 |

查看 `$CF19_RUN/dev_prompt_gradients_v1/reports/n50/` 里的 `summary.json` 和 `tasks.csv`。如果原始 Object02 的计划匹配且分数完整，会一起列出，无需重跑。各任务子目录包含逐窗口的 `per_prompt.csv` 和 `swaps.csv`。汇总表的 `own_cos`、`gap`、`own_win` 针对实际请求，`both_win`、`grad_cos`、`ref_cos` 比较实际请求和原始训练指令。四个新增任务共享源场景，分别报告，不把它们视作四个独立布局。

两项诊断都支持 `check`、`prepare`、`score`、`run`、`summary`。预检不渲染、不加载 GPU 模型。`run` 顺序执行回放与评分，评分后自动汇总。中断后重复同一命令，已完成的初态经过校验后会复用。若要改变设置，请另指定 `--work-dir`。交换实验的 `--starts` 和 `--atol` 必须与 `--original-dir` 中的原始实验匹配。两个实验均不修改测试配置或原始轨迹，也不测量闭环 Following。

## 3. 十六个正式测试任务

在锁定参数后运行。不要再据测试结果选参数、换模型或调整筛选规则。

```bash
cat "$CF19_O/selection.json"
cf19_test --dry-run
cf19_test
cf19_summary
```

Object03/05/06/10，Spatial 和 OOD 各 04/06/08/09/12/14。覆盖 8 个原始场景，每组 16 × 50 = 800 回合，三组共 2,400 回合。中断后执行 `cf19_test`。在测试阶段也可通过 `--task object03` 等参数逐任务运行已锁定的设置。完整汇总要求所有批次通过核对。

- 主指标为按原始场景等权的首次稳定抓对率。未抓取和歧义都在有效回合分母中。初始条件已满足的回合在各组一致排除并单列。执行错误阻止批次登记。
- 对照 Aligned 与基线、Aligned 与 Full、Full 与基线。查看完整任务成功率、首次抓错率、未抓取率、目标接触率、纠正和破坏的配对数。基线为使用相同重新规划规则的无引导 π0.5。另有按任务等权和按有效回合合并的结果。
- Spatial04/12、06/14 额外比较同初态、同观测、同随机条件下换指令能否两次都抓对。只复用原有回合，列明不能配对的原因。调参中另外检查 Spatial10/15。Spatial14 和 15 使用仓库实际发送的文件名指令和 `following_condition` 目标，保留原始 BDDL。
- 按原始场景进行 10,000 次配对重采样，报告 95% 区间。仅 8 个测试场景组和一个种子，区间应结合逐场景差异解读。正式测试的跨场景结论仅针对 Scorer 留出场景，π0.5 可能已在标准 LIBERO 同源场景训练。
- 结果位于 `$CF19_O/dev/` 和 `$CF19_O/test/` 的 `summary.json`、`by_task.csv`、`by_suite.csv`、`episodes.csv`。每个回合的目录可通过 `episodes.csv` 定位。完成并核实汇总前请保留 `rollouts/` 中的原始结果。

回传分析时，提供两个阶段的 summary.json 和 by_task.csv、selection.json，以及回放的 summary.json 与 summary.csv 即可。
