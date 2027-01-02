# CF19 训练初态上的引导与换位诊断

## 串行运行 S3、S5、S7 两项实验

在之前运行开发集和 Train6 的 Ubuntu 仓库使用同一套权重、初态和日志。若策略目录自定义，请沿用原来的 `CF19_PI`。脚本按阶段启动并退出本地服务，不需要预先打开策略服务。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
source pick_scorer/train6_diagnostics.bash
cf19_strengths check --n 10
time cf19_strengths run --n 10
```

`check` 仅核验输入、统计缺失批次。查看 `Dev S3/S5/S7` 行得到实验一的总新增条数，单独的 S7 行仅统计 S7。若已有 Baseline、两模型 S3、Aligned S5 和每任务前 5 条 C-last S5，则新增 125 条。保留原开发集锁定文件、S3 和 S5 批次凭证、C-best 和 C-last 权重。若报告缺少 Aligned S5 历史凭证，先核对 `probe_s5_h0_seed7/online` 的 `probe.json` 和 `dev/batches/aligned_s5_h0`。只复制汇总 CSV 无法核验原始批次。

`run` 自带预检，依次执行以下步骤。

1. 在五个开发任务上补齐 C-last S5、Aligned S7、C-last S7，合并三档强度和无引导对照。每任务取 0 至 9 号初态，比较完整 Following、排除 Spatial10 的任务均值、正确抓取及未抓取比例。报告写到 `$LROOT/online_strengths_xy_v1/reports/n10/`，重点查看 `summary.json` 和 `following.json`。
2. 读取 Train6 的 S3 及 S5/S7 原轨迹，在 OOD11、Spatial02、Spatial05 每任务的 5 个训练初态上复现首次闭爪前的每次查询。按 S3、S5、S7 串行执行，对两个 Scorer 使用相同的局部 Oracle 计算方法。保留原来的 `train6_direction_xy_v1`。每档独立保存在 `train6_direction_s{3,5,7}_xy_v1`，合并表在 `$LROOT/train6_direction_strengths_xy_v1/reports/n05/by_phase.csv` 和同级 `summary.json`。

`--n` 只设置开发集每任务初态数，默认 10。训练诊断固定每任务 5 个。日志位于 `$LROOT/logs/cf19_strengths_*.log`。失败时停止并显示阶段、退出码和日志路径。中断后用原命令续跑，复用通过核验的完整批次和完整轨迹缓存。可按需单独执行以下命令。

```bash
cf19_strengths dev --n 10     # 仅开发集
cf19_strengths phases         # 仅训练轨迹分阶段诊断
cf19_strengths summary --n 10 # 仅重建两个合并报告
```

单档诊断可用 `train6_direction run --strength 3 --n 5`，也可将 3 换成 5 或 7。显式指定强度会启用三任务、两模型、闭爪前全部查询的统一统计。省略强度仍运行旧版 S3 诊断。正式测试及其选参文件不受影响。

## 早期的 Train6 单项诊断

这两项诊断读取现有 train6 的记录。保留原始 `rollouts/cf19_train6_*/.../trajectories/` 下的 JSON、每批 run_config.json、train6 的 probe.json 和批次记录、原训练索引、S3 开发集计划、两个 Scorer、π0.5 和 XY 校准目录。单独复制汇总表无法复原观测。

## 在 sen1553 上执行

在同一个 Bash 终端运行。若 π0.5 在自定义位置，先按原来的设置导出 CF19_PI。无需另开策略服务。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
source pick_scorer/train6_diagnostics.bash
train6_direction check --n 5
train6_swap check --n 5
```

先试跑每个任务的首个训练初态。成功后扩至每任务 5 个初态。每条 run 命令按阶段串行执行，任何阶段出错都停止，日志写入 `$LROOT/logs`。重跑同一命令会核验并复用已完成的缓存。单个未完成的初态会重新执行。

```bash
train6_direction run --n 1
train6_swap run --n 1

train6_direction run --n 5 && train6_swap run --n 5
```

也可逐步执行，两种用法任选其一。

```bash
train6_direction prepare --n 5
train6_direction score --n 5
train6_direction replay --n 5
train6_direction summary --n 5

train6_swap prepare --n 5
train6_swap score --n 5
train6_swap summary --n 5
```

两个命令的 `--n` 都是每任务取前几个**已选训练初态**。Object01 和 Spatial05 从 4 开始，OOD11 从 0 开始，Spatial02 从 12 开始。可用 `--tasks ood11 spatial05` 执行子集，子集汇总另存。此实验不读正式测试任务的轨迹，不训练或替换 Scorer。

## 实验一 · 区分梯度、生成动作和实际运动

- `train6_direction` 默认覆盖 Object01、OOD11、Spatial02、Spatial05，共 60 条已保存轨迹。按日志在仿真器中复原起始观测和每一步机器人状态，记录每步末端位置和候选物体距离。默认检查 t=0、15、30 以及产生首次闭爪的最后一次策略查询，去重并忽略闭爪之后的查询。没有闭爪则取最后一次查询。可用 `--all-queries` 单独缓存所有闭爪前查询。
- Baseline 路径的同一观测分别供两个 Scorer 比较。两条被引导路径各自只用生成该路径的 Scorer，以便检查闭环偏移。比较模型时优先看 baseline 路径。固定图像、状态、指令和每个查询的随机键，各生成关闭引导和开启 XY S3 引导的动作。沿用 seed 7、10 个去噪步、后 5 步单位范数引导、首次闭爪停止。验证实际执行分支与日志中的动作吻合。出现差异时先核对模型、环境版本和数据。
- 每个分支重置到同一初态，重放日志前缀，执行最多五步，遇到闭爪或终止提前结束。比较相同长度的动作前缀。每个窗口相互独立，原轨迹的 Pick 和 Following 保持不变。几何信息仅用于诊断。
- 默认记录去噪中的原始梯度。若 JAX 回调不兼容，可用 `train6_direction run --n 1 --no-trace` 和同一选项的全量命令单独运行，保留原动作梯度与开关引导分支，去噪梯度列留空。不要混用两种缓存。

默认输出位于 `$LROOT/train6_direction_xy_v1/reports/n05/`。

| 文件 | 解释 |
|---|---|
| summary.json、by_step.csv | 分任务、路径、Scorer 和时点统计。all 是所有选中窗口的平均，last_query 和具体时点可能重叠，不能重加 |
| windows.csv | 一行是同一查询下的一对局部分支。common_steps 是共同执行步数。仅完整五步计算梯度方向指标 |
| paths.csv | 日志中实际路径每步的末端和目标距离。step 是已经执行的动作数，位置单位 m，距离单位 mm |
| episodes.csv | 原始轨迹的首次抓取、接触、Following、闭爪时位置与距离。close_step 为零起算的闭爪动作下标，空值表示无闭爪，此时 end 为回放末端 |

方向参考为未引导分支五步终点到指令目标的 XY 向量，经训练所用共享 J 的转置映射。grad_cos 是未引导动作上的原始梯度余弦，flow_cos 是后五个去噪步原始梯度相对同一参考的平均余弦，delta_cos 是实际生成动作差值的 XY 余弦。grad_gap 比较目标余弦与最强竞争物余弦。余弦只评价方向，零向量留空。

物理收益固定窗口开始时的物体位置。gain_mm 等于关闭引导的终点目标距离减去开启引导的距离。on_margin_mm 等于引导后最近竞争物距离减去目标距离。relative_gain_mm 为打开引导后 margin 的增量。三者均按 XY 计算。收益为正且 margin 仍为负表示已有纠偏但终点仍离其他物体更近。实际闭环 paths.csv 用每步实时物体坐标，需结合高度、闭爪和接触判断。

## 实验二 · 目标移动后梯度是否跟随

只用三项失败任务的 Baseline 轨迹。OOD11 交换苹果与饼干盒，Spatial02 交换烤盅与饼干盒，Spatial05 交换烤盅与托着黑碗 1 的整组饼干盒。保留堆叠关系。在原布局及换位布局中重放相同控制，对同一指令计算两侧梯度，并额外检查交换对象的指令。最多 45 个配对窗口，按实际跳过原因报告覆盖率。没有运行换位布局的整条闭环策略。

默认输出位于 `$LROOT/train6_swap_xy_v1/reports/n05/`。summary.json 的 requested 指标对应原任务指令，windows.csv 的 requested=True 是对应行。Both 表示梯度在换位前后都更偏向目标当时所在的位置且余弦为正。BothAll 要求目标两次都胜过所有露出的候选物。SameSite 表示两次都偏向同一个空间位置。NewGain 衡量换位后梯度对新位置余弦的增量。若参考方向变化很小，单独的高 GradCos 不足以诊断位置偏好。

两项实验均为训练初态诊断。不同窗口来自同一轨迹，不能当成独立的成功率样本。

## 实验三 · Oracle XY 在线诊断

仅使用三个训练任务。Spatial05 取初态 4–8，OOD11 取 0–4，Spatial02 取 12–16。复用已核验的 Baseline、Aligned S3、C-last S3 共 45 条轨迹。Oracle 各强度每任务新增 5 条，合计 45 条。保留前两项诊断的输入文件，无需重新导出特征或训练。运行前先停止其他占用同一 GPU 或端口的服务。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source pick_scorer/train6_diagnostics.bash
train6_oracle --dry-run
train6_oracle --pilot
train6_oracle
train6_oracle --summary-only
```

预检查不启动仿真和 GPU。试跑 Spatial05 S3 的 5 条轨迹，通过后全量只补 40 条。也可先运行 `train6_oracle --strengths 3`，再运行不带选项的全量命令。程序自动启动本地服务，按强度串行运行。中断后重复执行，已核验的整批跳过，未完成批次重新运行。每个批次 5 条。仅汇总时加上与原命令相同的 `--pilot` 或 `--strengths` 选项。

闭爪前每次重规划，先用当前观测和查询随机键生成未引导动作。在独立、无渲染的仿真环境中复原初态、预热和已执行的动作，核对当前仿真状态与末端位置，再执行未引导的前 5 步。以查询时真实物体中心与预演终点的 XY 差计算 `normalize(J.T @ delta_xy)`。该方向在本次查询的后 5 个去噪步保持固定。复用普通引导的动作反归一化链式法则、单位范数和随机键，第一次真正执行闭爪后清空队列并关闭引导。预演中的闭爪不改变主轨迹。Oracle 依赖仿真真值，只用于诊断，不计入正式评测，也不保证给出最佳抓取方向。

报告在 `$LROOT/train6_oracle_xy_v1/reports/`。完整实验位于 `n05/`，试跑位于 `pilot/`，仅 S3 位于 `n05_s3/`。查看 `summary.json`、`episodes.csv`、`by_task.csv` 和 `queries.csv`。原始视频和轨迹在 `rollouts/cf19_oracle_*/`，命令日志在 `$LROOT/logs/`。

- 先对比同强度 S3 各方法的 Pick、Following、NoPick。再比较 Oracle S3、S5、S7，检查增强引导是否增加未抓取。
- `gain_mm` 是关闭引导与实际引导两条局部分支的终点距离差，`progress_mm` 是从窗口起点到实际终点的接近量。两者均以查询时目标位置为准。实际执行不足 5 步的窗口留空。
- `live_xy_over_1` 和 `base_xy_over_1` 统计共同前缀中任一 XY 分量绝对值超过 1 的动作步数。保留原始控制，便于排查高强度下的越界情况。

## 实验四 · Aligned 与 C-last 的 S5、S7 配对评估

在跑完 Train6 S3 和 Oracle 的同一台 Ubuntu 主机、同一仓库目录执行。保留原始权重、索引、校准文件以及 `train6_s3_h0_seed7`、`train6_oracle_xy_v1` 对应的批次记录和 `rollouts/` 轨迹。保持此前的 `CF19_PI` 和 `LROOT` 路径。服务自动串行启动。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source pick_scorer/train6_diagnostics.bash
train6_strengths --dry-run
time train6_strengths
train6_strengths --summary-only
```

首次预检应显示 `controls 90 | pending batches 12 | new episodes 60`。每批 5 条，Spatial05 使用 4–8，OOD11 使用 0–4，Spatial02 使用 12–16。每个强度先运行 Aligned，再运行 C-last。保持 seed 7、XY 单位范数、10 次去噪的后半程、每次执行 5 步、首次闭爪停止。新轨迹使用常规 Scorer，Oracle 仅作为单独标明的历史参考。

可先运行 `time train6_strengths --strengths 5` 完成 30 条并查看 S3/S5 汇总，再运行 `time train6_strengths` 补齐剩余 30 条并生成完整汇总。中断后重复原命令，已核验批次会跳过，未完成批次重新执行。仅查看部分结果时使用相同的 `--strengths 5` 或 `--strengths 7` 加上 `--summary-only`。

完整报告位于 `$LROOT/train6_strengths_xy_v1/reports/n05/`，单独强度报告位于 `n05_s5/` 或 `n05_s7/`。查看 `summary.json` 的同强度对照和逐档强度变化、`by_task.csv` 的分任务结果、`episodes.csv` 的逐初态结果。日志在 `$LROOT/logs/train6_strengths_*.log`，新增轨迹在 `rollouts/cf19_train6_strengths_*/`。这组训练初态诊断不参与开发集选参和正式测试。

## 实验五 · 在五个开发任务上比较 S7 和 S3

在原 Ubuntu 仓库执行。保留开发集的 `validation_v1/online`、`$LROOT/online_s3_h0_seed7`、训练索引和 Aligned、C-best、C-last 权重。C-best 仅用于核验原 S3 计划。使用原来的 π0.5 路径和 LIBERO 配置，无需单独启动服务。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
git pull --ff-only origin main
source pick_scorer/train6_diagnostics.bash
cf19_dev_s7 --n 10 --dry-run
time cf19_dev_s7 --n 10
cf19_dev_s7 --n 10 --summary-only
```

每任务取前 10 个初态（0–9）。在 Object02、OOD10、OOD15、Spatial10、Spatial15 上复用 Baseline、Aligned S3、C-last S3 共 150 条。首次执行只为 Aligned 和 C-last 各新增 50 条轨迹，每批 5 条，共 20 批。S7 沿用 XY 单位范数、seed 7、后 5 个去噪步引导、每 5 步重规划、首次闭爪停止，额外步数上限为 0。中断后重复原命令，已核验的完整批次会跳过。增加 `--n` 时可复用已有批次，取值为 5 至 50 的 5 的倍数。

报告在 `$LROOT/online_s7_h0_seed7/reports/n10/`。查看 `summary.json` 的 Pick、Following 和 NoPick，以及 `following.json` 的配对增减和排除 Spatial10 后另外四个任务的平均 Following。此次开发集诊断保留原来的 `selection.json`，不运行正式测试。

## 实验六 · 逐次重规划检查 S7 梯度

这一步独立读取实验四中两个模型各自在 OOD11、Spatial02、Spatial05 上的 S7 轨迹，共 30 条。保留 Train6 S3 和 S7 的计划、批次记录、原始 `rollouts/` 下的轨迹 JSON 和配置，以及原 XY 校准目录。复用同一 Bash 环境，和实验五串行执行。

```bash
train6_direction check --strength 7 --n 5
# 可选。先检查 Spatial02 的首个训练初态，两个模型各一条。
time train6_direction run --strength 7 --tasks spatial02 --n 1
time train6_direction run --strength 7 --n 5
train6_direction summary --strength 7 --n 5
```

`--strength 7` 自动覆盖首次闭爪前的每次重规划，包括发出首次闭爪的查询。未闭爪的轨迹检查至结束。逐次恢复原状态，使用原观察和噪声键复现 S7，并核对已执行的动作和末端位置。用同一状态下关闭引导的动作预演 5 步，再按实验三的公式计算该状态的 Oracle 方向。此过程只做局部回放，不新增在线轨迹。中断后可重复 `run`，每个阶段按轨迹复用完整缓存。省略 `--strength` 仍按实验一的 S3 规则运行。

完整报告在 `$LROOT/train6_direction_s7_xy_v1/reports/n05/`。按查询起点分为 [0,15)、[15,30)、30 至首次闭爪或轨迹结束。查看 `by_phase.csv` 的分段结果、`windows.csv` 的逐次记录及 `summary.json` 的覆盖情况。每段先对单条轨迹求均值，再对有有效数据的轨迹等权平均。

- `oracle_grad_cos` 比较未引导动作上的 Scorer 梯度与局部 Oracle 方向。`oracle_flow_cos` 比较实际引导的五个去噪步各自的原始 XY 梯度与同一参考方向，再取均值。方向未定义或未引导预演不足 5 步时留空。
- 若引导分支提前闭爪，仍可使用完整未引导预演计算方向。分段表中 `delta_cos`、`gain_mm`、`relative_gain_mm` 和 `on_progress_mm` 只统计两分支共同执行满 5 步的窗口。`gain_mm` 表示相对关闭引导多接近目标多少，`on_progress_mm` 表示从当前起点实际接近目标多少。注意对照每段有效轨迹数和完整窗口数。
