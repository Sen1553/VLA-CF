# 六任务验证命令

从 Ubuntu 的 VLA-CF 仓库根目录运行。沿用原 Full（第 12 轮）和联合训练（第 21 轮）。无需重训、合并新索引、重新标注或采集离线轨迹。只有第 3 节会启动 π0.5。命令文件只定义变量和函数，加载时不会启动任何实验。

| 任务名 | 在线任务 ID | 采集指令目标 / 对照物 | 数据划分 | 候选对 | 离线用途 |
|---|---:|---|---|---:|---|
| object01 | 0 | 奶油奶酪 / 字母汤 | validation | 38 | 错抓纠偏 |
| ood05 | 4 | 杯子 / 黑碗 1 | validation | 35 | 错抓纠偏 |
| spatial10 | 9 | 烤盅旁的碗 / 盘子旁的碗 | test | 255 | 纠偏及保持 |
| object09 | 8 | 字母汤 / 巧克力布丁 | validation | 40 | 错抓纠偏 |
| ood01 | 0 | 可乐罐 / 黑碗 1 | validation | 20 | 错抓纠偏 |
| object04 | 3 | 沙拉酱 / 烧烤酱 | validation | 20 | 正确动作保持 |

以上共 408 个双目标 Instruction Swap，尚未扣除近抓、闭爪、接触、动作超界等情况。初态数和有效标签数以 `mt_check` 输出为准。只有 Spatial10 属于当前 Scorer 整任务留出，且此前已分析过。五个 validation 任务是训练见过的任务，验证集参与过选模，请分开报告。多次出现的窗口不等于独立轨迹。OOD13 没有 validation 对。Spatial03 和 Spatial13 的部分物体组合与其他任务重叠，现有物体对筛选无法安全分开，这次未加入。

## 0. 终端 B 准备

每个新 Bash 终端都要在仓库根目录执行 `source pick_scorer/mt6_commands.bash`，函数只在当前终端生效。单独运行 `bash pick_scorer/mt6_commands.bash` 无法加载到当前终端。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
source pick_scorer/mt6_commands.bash
type -t mt_eval
mt_check
```

`type -t mt_eval` 应显示 `function`。如果提示文件不存在，先确认 Windows 端已将 `pick_scorer/mt6_commands.bash` 提交并推送到相同分支。

先检查 `mt_check` 是否顺利结束。每行的 `Swaps` 是物体对数量，`Valid` 是双侧梯度标签均有效的数量，`Wrong` 和 `Matched` 按真实采集指令是否对应实际抓取对象划分，`States` 是有效数据的不同初态数。若提示某个任务的物体对混入其他任务或没有可用标签，先跳过该离线任务。其他任务可单独进行。

若 `FEAT` 未设置，检查命令会在原数据目录和运行目录里按训练缓存摘要查找。若原缓存放在其他目录，设置 `FEAT` 为上次成功运行 test 时的 HDF5 绝对路径，然后重新运行 `mt_check`。若两个标签文件名不同，在 source 前设置 `MT_VAL` 和 `MT_TEST`。默认分别为 `$J/labels_xy_full_approach_trainval.npz` 和 `$J/labels_xy_full_approach_test.npz`。缓存和标签均不改动。

## 1. 梯度专项评估

建议先跑前三个任务，各覆盖一个 suite。每行单独执行，对同一批窗口分别计算 Full 和 Aligned。函数使用 `pick_scorer.evaluate --object-pair`，每种模型的结果单独保存。

```bash
mt_eval object01
mt_eval ood05
mt_eval spatial10
```

扩展到另外三个任务。

```bash
mt_eval object09
mt_eval ood01
mt_eval object04
```

对原来抓错的窗口，查看 `Collection alternate` 的 `cos`、`positive`、`prefer_own`。对原来抓对的窗口，查看 `Collection matched`。`swap_both` 统计同一窗口换指令后两个梯度各自偏向对应目标的比例。某一分支的样本数为零时显示缺失。例如本批 Object04 不能用于估计错抓纠偏。单边样本的偏好准确率不能单独证明模型能区分两个目标。

## 2. 五步仿真回放

### 2.1 导出动作

只使用每条指令自己的梯度，先取 XY，再对五步合计扰动做 L2 归一化，预算 0.05，seed 7。每个任务导出两种模型的动作。若 `$RUN/ablation_spatial10_v1` 存在原版的 `xy05.json`、`xy05.jsonl` 和 `manifest.json`，自动沿用 Spatial10 的旧 Full 回放。

```bash
mt_export object01
mt_export ood05
mt_export spatial10
mt_export object09
mt_export ood01
mt_export object04
```

### 2.2 首次试跑

`mt_replay` 和 `mt_online` 使用当前仓库的 `libero/libero` 资源。函数会在 `$MT_ROOT` 下生成独立的 LIBERO 配置，仅在调用期间设置 `LIBERO_CONFIG_PATH`，保留其他仓库和 `~/.libero/config.yaml` 的设置。原始采集记录的 BDDL 校验仍然生效。若旧版本因找不到 BDDL 中断，更新代码后在终端 B 重新执行 `source pick_scorer/mt6_commands.bash`，直接重试中断的回放。

```bash
mt_replay object01 check
mt_replay object01 pilot
```

第一行只校验。第二行分别试跑最多 5 个窗口。确认两份试跑的 `complete` 与请求数相同再正式运行。检查其他任务时替换任务名即可。原回放对动作超界的窗口保持排除。

### 2.3 正式运行

一次跑一行。每组在同一模拟器初态回放原始命令、两条不同指令的引导命令和对应随机对照。若某个过程失败，`&&` 会阻止该行后面的汇总。

```bash
mt_replay object01  && mt_motion object01
mt_replay ood05     && mt_motion ood05
mt_replay spatial10 && mt_motion spatial10
mt_replay object09  && mt_motion object09
mt_replay ood01     && mt_motion ood01
mt_replay object04  && mt_motion object04
mt_summary
```

优先看 `alternate label_valid`，比较与第 1 节同一批有效错抓窗口中的 `XY old>new`。检查相对 XY 增益是否提高、是否超过随机与换指令分支，再检查 `absolute_mm` 了解对指令物体本身的三维接近量是否提高。用 `matched label_valid` 看抓对时的损害。旧阶段表只适用于 Spatial10，不将其他任务的 `label_valid` 当成同一个早中期定义。

## 3. 在线验证

设定 XY、单位范数、强度 5、去噪后 5/10 步、每次执行 5 个控制步、首次闭爪后停引导，seed 7。强度 5 复用此前在线仿真设置，与离线 L2 预算 0.05 的单位不同。单卡串行并启用低负载模式，保留 MP4。使用 25–29 号初态，避开之前重点查看的 20–24。

### 3.1 终端 A 启动原模型

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source pick_scorer/mt6_commands.bash
mt_serve full
```

等服务就绪，确认 `scorer_sha256` 以 `7af03251` 开头。默认服务端口 8001。

### 3.2 终端 B 跑原模型

继续使用第 0 节的终端 B。每行一次运行 5 条引导、5 条无引导。先看第一行是否 `valid_pairs=5` 和 `excluded=0`，再运行其余任务。仅想试跑三个任务时，两轮都只跑前三行。

```bash
mt_online full object01 25
mt_online full ood05 25
mt_online full spatial10 25
mt_online full object09 25
mt_online full ood01 25
mt_online full object04 25
```

### 3.3 终端 A 切换模型

原模型客户端全部结束后，在终端 A 按 Ctrl+C 停止服务，然后执行下一行。确认 `scorer_sha256` 以 `c831b0c2` 开头。

```bash
mt_serve aligned
```

### 3.4 终端 B 跑联合模型

```bash
mt_online aligned object01 25
mt_online aligned ood05 25
mt_online aligned spatial10 25
mt_online aligned object09 25
mt_online aligned ood01 25
mt_online aligned object04 25
```

`mt_online` 的第一个参数区分日志目录。实际模型由终端 A 加载，切换时必须重启服务。第三个参数是批次首个初态的编号，每批固定 5 个，不表示要跑 25 条。重复初态会触发重复检测。

### 3.5 终端 B 按任务汇总

```bash
mt_compare object01
mt_compare ood05
mt_compare spatial10
mt_compare object09
mt_compare ood01
mt_compare object04
mt_summary
```

每个任务独立核对服务权重、实验设置、初态、指令、随机键及两次无引导执行是否一致。无引导对照只计一次。每个任务共执行 20 条轨迹，5 个配对初态。跑 3 个任务共 60 条，跑 6 个任务共 120 条。看 `full_to_aligned` 的 `wrong_to_correct`、`correct_to_wrong`，并检查 `no_pick`、`following_success_rate` 和 `transitions`。5 个初态仅用于小规模验证。不要把 `no_pick_to_correct` 当作 `wrong_to_correct`。

## 结果、重试与扩展

- 结果在 `outputs/pick_scorer/hybrid_v3_full/mt6_v1/<任务名>/`。重点保留 `full.json`、`aligned.json`、`motion.json` 和 `online.json`。`mt_summary` 可随时查看已经完成的部分，短横线表示缺失或尚未完成。表中余弦和相对 XY 只显示原错抓组，XY 单位为 mm。Object04 的保持效果看具体 JSON。
- 完整轨迹和视频在 `rollouts/mt6_v1_<任务名>_<full或aligned>/`。汇总前务必确认终端 A 的权重与 B 的目录名一致。两批初态和种子保持一致。
- 输出文件禁止覆盖。若仅第二个模型中断，可按需单独执行 `mt_eval object01 aligned`、`mt_export object01 aligned` 或 `mt_replay object01 run aligned`。汇总失败只重试 `mt_motion object01` 或 `mt_compare object01`。不删除旧数据。
- 新一轮可在两个终端加载函数前设置 `MT_TAG=mt6_v2`。若扩大到更多初态，同一轮在两个服务下分别增加起点 30、35、40、45 的批次，最后再做在线汇总。不同批次不要混入已汇总过的目录。
- 这套命令只使用已存在的评估程序。要测量三个 suite 的整任务泛化，需要重新设计训练时的任务留出。本轮不重划已有测试集。

## 4. Aligned 强度与提前停止实验

复用 `mt6_v1/<任务>/online.json`，每个任务仍用初态 25–29。已有的 Baseline、Full 强度 5 和 Aligned 强度 5 沿用原记录。新增配置只用 Aligned，不重训，不需要额外的离线回放。

在 Ubuntu 的两个 Bash 终端分别加载函数。此前设置过其他 MT_TAG 时先切回原实验目录。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
export MT_TAG=mt6_v1
source pick_scorer/mt6_commands.bash
```

在终端 B 先执行 `mt_sweep_summary`。首次应看到 30 个配对初态，Baseline、Full 和 Aligned 分别抓对 6、7、9 次。若只想检查命令和配置，可执行以下命令，无需启动服务。

```bash
"$LAB" -m eval.sweep_aligned --reference "$MT_ROOT" --checkpoint "$ALIGNED" \
  --strength 5 --max-steps 20 --tasks object09 --dry-run
```

每行先在终端 A 启动服务，等待就绪，再运行终端 B 的命令。一个强度完成后在 A 按 Ctrl+C，再启动下一个强度。最后两行共用强度 5 服务。

| 比较条件 | 终端 A | 终端 B |
|---|---|---|
| 强度 1，首次闭爪停止 | `mt_serve aligned 1` | `mt_sweep 1` |
| 强度 2，首次闭爪停止 | `mt_serve aligned 2` | `mt_sweep 2` |
| 强度 3，首次闭爪停止 | `mt_serve aligned 3` | `mt_sweep 3` |
| 强度 5，最多 20 步 | `mt_serve aligned 5` | `mt_sweep 5 20` |
| 强度 5，最多 30 步 | 保持运行 | `mt_sweep 5 30` |

- `mt_sweep 强度 [步数上限 [任务名 ...]]` 的上限为 0 或省略时沿用首次闭爪停止。正数须为 5 的倍数。先运行 `mt_sweep 1 0 object09` 可试跑单任务，再执行 `mt_sweep 1` 会复核并跳过已经完成的任务。
- 上限按实际执行的机器人动作计，从等待动作结束后的第一个动作开始。20 步对应最多 4 次查询，30 步对应最多 6 次查询。每次查询仍然只引导后 5/10 个去噪步骤。首次闭爪和步数上限谁先到就停引导。后续继续执行任务。首次闭爪时两臂均照常丢弃队列余量并重规划。日志 `stop_step` 仍表示首次闭爪的零基下标，实际引导时长与原因见 `guided_steps`、`guidance_end_reason`。
- 每组依次运行 6 个任务，每任务 5 个初态，分别执行有引导和无引导，共 60 条轨迹。5 个新配置共 300 条轨迹，独立配对初态仍为 30 个。重复执行无引导用于核对初态、指令、动作摘要及结果。按任务释放仿真进程。中断后重跑同一命令，只有通过校验的完整任务会跳过。若已生成报告但校验失败，先检查报错，保留原始文件。
- 轨迹和视频保存在 `rollouts/mt6_v1_<任务>_sweep/` 的各配置目录中。`close_h20` 和 `close_h30` 对应两种步数上限。原有实验目录不变。

### 汇总与解读

在终端 B 运行 `mt_sweep_summary`。输出位于 `$MT_ROOT/aligned_sweep/` 的 `summary.csv`、`episodes.csv`、`summary.json`。本命令会从本机已有的原始 rollout 日志重建这些汇总文件，先在 Ubuntu 端执行再复制结果。每个配置只在六任务都齐全后显示总计，缺失任务列为 pending。

- `Pick`、`Place`、`NoPick` 为首抓正确、完整任务成功、未抓取的次数。对不同强度优先比较 `+/-base`，对不同停止时机比较 `+/-s5`。两个数是相对对应参照新增的首抓成功数和损失数，含未抓取的转换。
- `XY_L2` 为前五步动作相对无引导的 XY 改变量中位数，单位为控制命令单位。`Steps` 为实际引导步数中位数，`CapHits` 为达到步数上限而停引导的次数。旧版记录缺失的字段显示短横线。
- `summary.csv` 中的 `validation` 汇总五个训练见过的任务，`spatial10` 单独列出。先用验证任务比较参数，保留 Spatial10 作探索性整任务留出对照。原始六任务结果已被查看，正式结论需要额外未用于调参的初态或任务。
