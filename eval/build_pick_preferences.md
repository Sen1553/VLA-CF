# 离线构造 pick 偏好数据

如果已经有 V2 索引，可用[几何规则和 VLM 分阶段标注](build_vlm_preferences.md)重新检查接近阶段的窗口。三个套件共用同一套候选与配对规则。默认让 VLM 判断早期关键比较，并复核中后期的疑难比较。其余明确的运动由几何规则判断。生成的混合索引支持按运动证据调整训练采样。

入口是 `eval/build_pick_preferences.py`。它读取 `collect_pick_data.py` 生成的 HDF5，自动完成初态分组划分、窗口筛选、目标弱标注和偏好配对。不需要加载 π0.5、启动模型服务或运行仿真，也不会修改原 HDF5。

## 运行

在仓库根目录运行（Python 3.8+，使用采集环境已有的 `numpy`、`h5py`、`tyro`）：

```bash
python eval/build_pick_preferences.py \
  --args.hdf5_path datasets/libero_cf_pick/object04_fresh_01/picks.hdf5 \
  --args.output_dir datasets/libero_cf_pick/object04_fresh_01/preferences_approach_v2
```

输出目录必须尚不存在，避免覆盖已有划分或标注。重新试验规则时另选目录。无需先运行 `pick_action_windows.py` 或 `inspect_pick_data.py`；入口会直接调用窗口提取逻辑。

合并多次采集的 HDF5 可以追加 `--args.additional_hdf5_paths path/to/supplement.hdf5`。相同 `split_group_id` 的重复轨迹始终进入同一集合。完全重复的路径或文件内容会被拒绝。原始 HDF5 和偏好目录需要一起保存；索引使用相对路径，保持目录相对关系即可跨机器移动。

## 默认规则 · 当前动作和接近趋势

默认使用 `--args.label_mode directional` 和 `--args.directional.version v2`。按初态分组划分后，从有效抓取轨迹提取完整执行的查询，默认每窗 5 步。抓错采集指令目标的轨迹也可使用。标注对象始终以首次稳定抓起的实例为候选，抓过其他物体则排除整条轨迹。含抓握接触、到达或跨过首次稳定抓取的窗口都跳过。旧版没有 `first_pick_observation_index` 的数据沿用 `pick_end_observation_index`。复现单窗口、只看末次尝试的规则可追加 `--args.directional.version v1`。

**强监督，权重 1。** 标记为 `cosine_and_relative_progress`。

设末端位移为 $v=p_{t+5}-p_t$，物体方向为 $r_i=x_i(t)-p_t$。使用三个空间维度，物体位置固定在窗口起点。计算每个候选物体的方向余弦 $c_i=\cos(v,r_i)$ 和距离缩短量 $d_i=\|r_i\|-\|r_i-v\|$。对实际抓取实例 $g$，以下三项都要达到同一个容差 $m$。

1. 目标接近量 $d_g$。
2. 方向优势 $\|v\|(c_g-\max_{i\ne g}c_i)$。乘以位移长度将余弦差转换成米。
3. 相对接近量 $d_g-\max_{i\ne g}d_i$。

容差 `--args.directional.margin_m` 默认为 0.002 米。两项优势各自和最强竞争者比较，竞争者可能不同。静止、方向无法定义或目标接近量不足的窗口直接跳过。可从 `windows.jsonl` 的 `evidence` 检查两项优势 `projected_margin_m` 和 `relative_progress_m`。

**弱监督，权重 0.5。** 当目标接近量达标、优势不够明确且没有其他物体符合强监督条件时，检查以下证据。权重是第一版试验设定。

1. 当前动作已有转向迹象。将上一窗和当前窗的位移缩到二者中较短的长度，在当前起点分别计算目标相对于竞争者的方向优势。相对两名最强竞争者的优势增量都须至少为 $m$。匀速直行或只改变速度都无法通过。
2. 只用后续两个窗口确认趋势。默认取当前 5 步及之后 10 步，每 5 步到目标的距离都至少缩短 $m$，单步后退不超过 $m$。后续 10 步整体也须满足三项强监督条件。物体中心固定于当前窗起点，候选物体在此期间移动超过 $m$ 则跳过。
3. 从前一窗开始到未来段结束须连续张爪、无抓握接触，且结束时尚未达到首次稳定抓取。缺少前后数据时不补帧。前后动作仅参与离线判断。训练始终读取当前窗起点图像、评价指令和实际执行的当前 5 步动作。窗口长度变化时前后范围按窗长同比变化。

**重试和共享动作。** 末次重新张爪之前的窗口也可参与，但要求整窗夹爪打开，且本次闭爪时末端最靠近最终抓取物体，距离比第二近的物体至少小 $m$，且不超过目标与最近邻间距的一半。该几何条件只能近似判断失败尝试的对象。不同初态、布局和数据划分之间不比较共享动作。同一初态重复轨迹若抓取了不同对象，在首次尝试的同一时刻，起点间距不超过较短的位移长度、两段位移缩至该长度后相差不超过 $m$，则跳过难以区分的动作。两段运动长度均需达到 $m$。缺少可比重复轨迹时只能依靠单轨几何判断。

两种监督都属于 `directed_motion`，默认无阶段配额，偏好对按两侧较小权重计算训练损失。仍只生成 `instruction_swap` 与 `cross_trajectory`。查看 `report.json` 的 `supervision`、`pairing.split_counts` 和 `windows.jsonl` 的 `abstain_reason`、`evidence.approach` 可核查强弱分布、跳过原因和转向依据。换指令对可以使用全部合法且唯一描述的候选。仅跨轨迹对沿用每类至少两条已筛选训练轨迹的默认限制。验证指标不按上述置信度加权。验证集若只有一种目标，无法检验跨轨迹排序。

**指令与场景。** 使用 Object、Spatial、OOD 的 `task_spec_json.conditions` 确定所有几何竞争对象。根据 `following_condition`、记录的指令和 BDDL 初始关系区分实例。OOD 参照物以 BDDL 初态中实际占用该位置的物体为准。缺少唯一指令的实例仍参与几何比较，跳过其语言重标。同源场景沿用原始初态分组，配对另用 `scene_variant_id` 隔离不同的盘子任务布局。不要混用旧索引和新特征。切换规则后需用新目录重新导出特征并训练评分头。

## 离线核查窗口标注

生成偏好索引后，在仓库根目录运行下面的命令。Windows 和 Ubuntu 使用同一命令，依赖 Python 3.8+、`numpy`、`h5py` 和 `Pillow`。生成时保留偏好目录和原始 HDF5 的相对位置，脚本会核对文件哈希、查询步数与起点。

```bash
python eval/visualize_pick_windows.py --preferences-dir datasets/libero_cf_pick/object04_fresh_01/preferences_approach_v2
```

浏览器打开同级的 `preferences_approach_v2_review.html`。HTML 内嵌了画面、指令和标注，跨机器查看时只需复制该文件。重复运行用 `--output other_review.html` 指定新文件名。大批量数据可加 `--endpoints-only` 仅保存首尾帧，或用 `--summary-only` 只看统计，后者无需 Pillow。

建议先按实际抓取物体筛选，检查距首次闭爪的覆盖率，再抽查弱监督。首次闭爪统计只含结束早于首次闭爪且无抓握接触的窗口。时间轴实色代表强监督，斜纹代表弱监督，灰色代表跳过。紫色虚线为离线标注使用的后续运动。

1. **阶段分布** 按窗口起点除以首次稳定抓取步数，将整段 pick 三等分。前段为 [0, 1/3)，中段为 [1/3, 2/3)，后段从 2/3 开始。重试时间算在内。距离取起始帧末端到实际抓取实例中心的三维距离，分为 ≤10 cm、>10 至 20 cm、>20 cm。分段仅供分析。图表展示已标注窗口的构成，表格的标注率为该行已标注数除以候选数。每个索引窗口只计一次，与复用它的偏好对数量无关。
2. **逐窗检查** 点击时间条或轨迹中的格子，切换主视角和腕部视角。5 步动作对应从 t 到 t+5 的 6 帧观测。左右方向键切换窗口。右侧展示索引中的结果和根据原始坐标复算的证据。下方投影用世界坐标，判定始终使用三维运动。采集指令可能与实际抓取对象不同。
3. **抽查建议** 按实际抓取物体、数据划分和初态分别检查。先看前段已标注的窗口，再切到“按阶段”查看常见跳过原因。标记“合理”“存疑”“错误”后可再次点击取消。标记只保存在当前浏览器，建议导出 CSV 备份。导出范围为当前页面筛选结果，重置后从阶段分布页可导出全部。报告和标记均不会改写索引、HDF5 或训练标签。

## 旧版阶段规则

复现实验可指定 `--args.label_mode legacy`，仅适用于 Object 的篮筐任务。下列分阶段回溯、早期窗口选择和阶段权重只在这一模式生效。

1. **按初态划分。** 使用 `split_group_id`，默认每个场景按初态数划分 70% train、10% validation、其余 test，随机种子 7。相同初态的重复 rollout、所有窗口和重标指令都随原组划分。
2. **提取候选窗口。** 仅取已完成且确认有效 pick 的轨迹，包括抓错目标的轨迹。每个窗口是一次 query 实际执行的完整 5 步。短 query 跳过，不补零、不接入未执行 proposal。时间对齐损坏会报错。
3. **排除抓过不同物体的轨迹。** 对有效 pick 检查全部已提交观测，包括首次抓取前的失败尝试和末次查询尾段。只要另一个物体满足下述抓握条件，就将整条轨迹标记为 `multiple_grasp_targets`。所有候选窗口都弃权，不参与类别统计、匹配或配对。相同物体的重试仍可保留。
4. **判断窗口目标。** 以记录的首次有效 pick 为锚点，结合末端和物体位置、接触、夹爪命令及物体运动，回溯最近一段规则支持的尝试。同一条轨迹的所有 `auto_labeled` 窗口共用 `actual_picked_object_id` 作为 `window_target_object`。共同起始动作、证据不足和目标不明确的窗口弃权，目标为 `null`。
5. **检查完成 query 的尾段。** 窗口跨过首次 pick 时，额外要求后续仍闭夹、物体保持抬升且稳定跟随末端。掉落或明显相对滑动的尾段弃权。旧文件回退使用 `pick_end_observation_index`，不会重写旧检测结果。
6. **寻找目标选择窗口并限制长轨迹权重。** 先从已标注的训练轨迹确定有正例支持的类别，再按下文规则找出成对的 `target_selection` 窗口。默认每条轨迹每阶段最多选 4 个。早期选择优先同初态和较早的配对，`approach`、`pregrasp`、`grasp` 各自按时间均匀选取。`--args.max_windows_per_trajectory_phase 0` 取消每阶段数量限制。
7. **确定类别并配对。** 跨轨迹对默认要求每个物体在训练集中至少有 2 条已筛选轨迹。换指令对使用可唯一描述的合法候选。早期目标选择窗口沿用其已验证的运动比较。

抓握证据取自原始 HDF5。对实际 pick 以外的物体，任意一帧满足以下任一条件即排除整条轨迹。

- 仿真器的 `grasp_contact` 为真，且该帧对应闭爪命令或物体抬升达到采集时的 `lift_height` 阈值。第 t 帧观测对应第 t−1 步动作。
- `co_motion_valid` 为真，物体达到采集器的稳定跟随判据。旧版 HDF5 缺少此字段时仅使用上一条规则。

仅靠近其他物体、空夹或碰动物体不会触发整条排除。短暂夹住再松开也可能被排除。采集默认在首次稳定抓取处结束，`--args.finish_query_after_pick` 最多延长到本次查询结束，之后的动作无法判断。查看 `report.json` 的 `episode_exclusions` 统计被过滤的轨迹数，按 `episodes.jsonl` 的 `exclusion_reason` 和 `other_grasps` 核查物体、观测帧号及证据类型。原始 HDF5 不变。

回溯规则不等同于精确的尝试分割，未明显退离或开夹的重试仍可能相连。自动标签是规则支持的弱标签，不是人工确认的意图。`label_weight` 默认为 approach/pregrasp 1.0、grasp 0.5；这是可调整的训练权重，不是正确概率。默认距离阈值的单位是米，可通过 `--help` 查看 `--args.label.*` 参数。

### 旧版早期窗口如何进入训练

早期动作可能已经转向 salad，但机械臂离 BBQ 仍更近。程序允许这种窗口独立参加筛选。每个候选窗口仍用实际执行的 5 步，窗口起点无须落在原来的 18 cm 回溯范围内。以下默认值是 Object04 的试验起点。

1. 只检查最后一次重新张爪之后、首次稳定 pick 之前的开放夹爪窗口。窗口起点距目标超过 10 cm，当前步段无接触，物体没有明显移动。当前 5 步向各自目标接近至少 5 mm。
2. 在同一场景、同一数据划分、相同起始步数内比较抓取对象不同的轨迹。优先同初态，允许末端位置相差至多 25 mm、夹爪状态相差至多 10 mm、姿态相差至多 30°、两个物体各自位置相差至多 40 mm。两条轨迹上的物体连线方向也要一致。
3. 沿两物体的桌面连线比较末端 XY 位移和控制指令。位移差须超过噪声阈值，控制指令差同向。将两次水平位移缩放到相同长度后，方向差在连线上的投影仍须至少 5 mm。两条轨迹各自相对另一物体的接近量之和也要至少 5 mm。
4. 按场景、起始步和目标组合，使用训练集同初态、同抓取对象的重复轨迹估计噪声。取投影差绝对值的 90% 分位数，下限 5 mm。少于 5 个对照时用 10 mm。验证与测试沿用训练阈值或固定回退值。
5. 最多再向后看 5 步，要求两侧都没有净退离目标，累计分离量仍达到当前差异的 75%。后续观测只能否决短暂转向，不能给当前动作补充缺失的方向证据。模型始终只看窗口起点和当前动作。

核查 `report.json` 的 `target_selection`。其中 `recovered_windows` 只计此前弃权、现在入选的窗口。`links_by_split` 把互相匹配的两个窗口计为一条连接，每条连接通常生成两个方向的跨轨迹对。`windows.jsonl` 中的 `selection_links` 保存对端、实际差异、阈值与初态是否相同。符合早期基本条件但缺乏足够区分证据的弃权窗口标成 `common_prefix`，只用于核查。原规则已支持的接近窗口若未通过新配对，仍按原阶段处理。

使用 `--args.selection.no-enabled` 可关闭早期筛选、几何负例排序与新阶段采样，作为同一数据划分的对照。其余参数见 `--args.selection.*`。

## 正负样本的含义

假设训练集实际覆盖 salad 和 BBQ，窗口 W 的可靠目标为 BBQ：

- 匹配样本：W + “pick up the bbq sauce and place it in the basket”，`match_label=1`。
- 不匹配样本：W + “pick up the salad dressing and place it in the basket”，`match_label=0`。
- `instruction_swap`：上述两个样本组成一对，观测和动作完全相同，指令不同。
- `cross_trajectory`：固定 BBQ 指令，W 优于另一条 salad 轨迹的同阶段窗口；两侧分别使用自己的观测和动作。

新索引只生成这两种偏好对。即使两条轨迹的初态完全相同，后来的相机图像通常也有差别，配对时始终保留各自的观测。

几何标注路径中有 K 个拥有唯一描述的合法目标时，默认每个可配对窗口生成 1 个匹配样本、K−1 个不匹配样本及 K−1 个 `instruction_swap` 对。跨轨迹负例优先同初态，再按查询时间远近排序，两侧保留各自的观测和动作。默认每个正窗口最多 2 个跨轨迹负例，可用 `--args.max_cross_negatives` 调整。旧版 `target_selection` 只针对实际通过运动检查的竞争对象配对。

虽然沿用了包含 place 的自然语言指令，**标签只表示 pick 目标匹配，不能用于宣称完整 pick-and-place 成功**。跨轨迹排序的准确率也不能单独证明固定观测下的动作梯度有效，后续仍需验证动作敏感性和在线引导效果。

## 输出

| 文件 | 用途 |
| --- | --- |
| `manifest.json` | 配置、来源相对路径及 SHA256、合法/训练支持类别、标签语义；全部写入完成后才生成 |
| `episodes.jsonl` | 所有轨迹的初态组、数据划分、结束原因和窗口统计，包括未采用的失败轨迹 |
| `windows.jsonl` | 所有候选窗口的来源、query 起点、阶段、标签、证据和弃权原因 |
| `matches.jsonl` | 窗口与评价指令的匹配/不匹配样本 |
| `pairs.jsonl` | 正负样本 ID、配对类型和数据划分 |
| `report.json` | 覆盖类别、有效窗口、弃权原因、各集合样本量与缺类提示 |

这些文件仅存索引和标注，不复制图像/动作。`selected_for_training` 表示通过阶段限额的候选；实际参与训练的样本以 `matches.jsonl` 为准，并结合 `pairs.jsonl` 核查参与的比较。超时、含混、异常或未确认 pick 不会自动变成负样本。

开始训练前，查看 `report.json` 中 `pairing.scenes` 下的 `train_trajectory_counts`、`train_initial_state_counts` 和各集合 `supported_objects`。各 split 还分别提供按目标去重的轨迹数和初态数，避免把重复窗口当作新轨迹。按物体/阶段抽查若干接受及弃权窗口；不要仅为了消除缺类提示反复挑选随机种子。

## 供训练代码读取

在仓库根目录：

```python
from eval.pick_preference_dataset import PreferenceDataset

dataset = PreferenceDataset("datasets/libero_cf_pick/object04_whole_preferences_filtered")
dataset.validate_sources(check_hash=True)  # 启动时校验一次原始文件，不要每个 batch 重算
ids = dataset.pair_ids(split="train", pair_type="instruction_swap")
if not ids:
    raise RuntimeError("没有这类训练对，请查看 report.json")
pair = dataset.load_pair(ids[0])
positive = pair["positive"]
negative = pair["negative"]

# positive["inputs"] 只包含以下字段：
# image:       query 开始时的主视角 RGB
# wrist_image: 同时刻腕部 RGB
# state:       同时刻 proprio，通常 (8,)
# actions:     实际执行的动作，默认 (5, 7)
# prompt:      重标后的 scoring_prompt
# positive["match_label"] == 1，negative["match_label"] == 0
# 每侧另有 label_weight 和 metadata；pair["metadata"] 含配对类型。
```

读取器分别打开各侧的源文件并关闭，不跨 DataLoader worker 共享 HDF5 句柄。图像尺寸以原始采集配置为准。它不再翻转图像、不归一化动作、不转换 Tensor；后续模型适配器负责这些转换。仿真位姿、接触、未来帧和实际目标标签只用于离线标注，不会混入 `inputs`。

下一步见 [Object04 训练与在线引导](../pick_scorer/selection_guide.md)。

## Object04 第一轮采多少

现有 **50 个初态 × 2 次重复 = 100 条轨迹** 可先用于走通第一轮。默认对应 35/5/10 个初态组，约 70/10/20 条轨迹；实际有效数量取决于 pick 和窗口筛选。这里的 100 条是小规模试验起点，不是保证效果的样本量结论。跨轨迹比较的“两条轨迹”阈值只是纳入机制，不能视为足够的学习样本。

先看筛选后的各类轨迹和初态覆盖，再补采稀缺行为；不必让一个 prompt 覆盖全部 6 个目标。优先在已划入 train 的初态上补重复或换采集指令，不动留出的初态。合并时带上原文件，使用相同配置与种子；只增加既有初态组的重复轨迹不会改变划分。**增加新的初态组会重新分配组，因此不要在已开始实验后无记录地改变组集合。** 同一轨迹切出的窗口不算新增独立 rollout。

## 验证

```bash
python -m unittest eval.test_pick_directional eval.test_approach_pipeline eval.test_visualize_pick_windows eval.test_pick_instruction_catalog eval.test_build_pick_preferences eval.test_pick_window_labels eval.test_pick_target_selection eval.test_pick_preference_pairs eval.test_pick_preference_dataset eval.test_pick_action_windows
```

测试使用临时 HDF5 和合成几何证据，不依赖模型/GPU。真实数据上的自动标签质量仍应通过抽查确认。
