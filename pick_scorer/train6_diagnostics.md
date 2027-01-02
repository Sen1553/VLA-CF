# CF19 训练初态上的引导与换位诊断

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
