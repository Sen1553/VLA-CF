# 离线构造 pick 偏好数据

入口是 `eval/build_pick_preferences.py`。它读取 `collect_pick_data.py` 生成的 HDF5，自动完成初态分组划分、窗口筛选、目标弱标注和偏好配对。不需要加载 π0.5、启动模型服务或运行仿真，也不会修改原 HDF5。

## 运行

在仓库根目录运行（Python 3.8+，使用采集环境已有的 `numpy`、`h5py`、`tyro`）：

```bash
python eval/build_pick_preferences.py --args.hdf5_path datasets/libero_cf_pick/object04_whole_complete.hdf5 --args.output_dir datasets/libero_cf_pick/object04_selection_preferences
```

输出目录必须尚不存在，避免覆盖已有划分或标注。重新试验规则时另选目录。无需先运行 `pick_action_windows.py` 或 `inspect_pick_data.py`；入口会直接调用窗口提取逻辑。

合并多次采集的 HDF5 可以追加 `--args.additional_hdf5_paths path/to/supplement.hdf5`。相同 `split_group_id` 的重复轨迹始终进入同一集合。完全重复的路径或文件内容会被拒绝。原始 HDF5 和偏好目录需要一起保存；索引使用相对路径，保持目录相对关系即可跨机器移动。

当前指令生成器适用于 Object04 这类 `in <物体> basket_1_contain_region` 任务。合法目标来自每条轨迹的 `task_spec_json.conditions`；遇到其他关系或无法唯一命名的同类物体会报错，不会猜测空间指令。

## 处理步骤

1. **按初态划分。** 使用 `split_group_id`，默认每个场景按初态数划分 70% train、10% validation、其余 test，随机种子 7。相同初态的重复 rollout、所有窗口和重标指令都随原组划分。
2. **提取候选窗口。** 仅取已完成且确认有效 pick 的轨迹，包括抓错目标的轨迹。每个窗口是一次 query 实际执行的完整 5 步。短 query 跳过，不补零、不接入未执行 proposal。时间对齐损坏会报错。
3. **排除抓过不同物体的轨迹。** 对有效 pick 检查全部已提交观测，包括首次抓取前的失败尝试和末次查询尾段。只要另一个物体满足下述抓握条件，就将整条轨迹标记为 `multiple_grasp_targets`。所有候选窗口都弃权，不参与类别统计、匹配或配对。相同物体的重试仍可保留。
4. **判断窗口目标。** 以记录的首次有效 pick 为锚点，结合末端和物体位置、接触、夹爪命令及物体运动，回溯最近一段规则支持的尝试。同一条轨迹的所有 `auto_labeled` 窗口共用 `actual_picked_object_id` 作为 `window_target_object`。共同起始动作、证据不足和目标不明确的窗口弃权，目标为 `null`。
5. **检查完成 query 的尾段。** 窗口跨过首次 pick 时，额外要求后续仍闭夹、物体保持抬升且稳定跟随末端。掉落或明显相对滑动的尾段弃权。旧文件回退使用 `pick_end_observation_index`，不会重写旧检测结果。
6. **寻找目标选择窗口并限制长轨迹权重。** 先从已标注的训练轨迹确定有正例支持的类别，再按下文规则找出成对的 `target_selection` 窗口。默认每条轨迹每阶段最多选 4 个。早期选择优先同初态和较早的配对，`approach`、`pregrasp`、`grasp` 各自按时间均匀选取。`--args.max_windows_per_trajectory_phase 0` 取消每阶段数量限制。
7. **确定类别并配对。** 只将训练集中至少有 2 条已筛选轨迹支持的物体纳入主要类别。验证和测试结果不参与扩展类别。未覆盖的其余合法目标不作为“永远为负”的指令加入训练。

抓握证据取自原始 HDF5。对实际 pick 以外的物体，任意一帧满足以下任一条件即排除整条轨迹。

- 仿真器的 `grasp_contact` 为真，且该帧对应闭爪命令或物体抬升达到采集时的 `lift_height` 阈值。第 t 帧观测对应第 t−1 步动作。
- `co_motion_valid` 为真，物体达到采集器的稳定跟随判据。旧版 HDF5 缺少此字段时仅使用上一条规则。

仅靠近其他物体、空夹或碰动物体不会触发整条排除。短暂夹住再松开也可能被排除。采集默认在首次稳定抓取处结束，`--args.finish_query_after_pick` 最多延长到本次查询结束，之后的动作无法判断。查看 `report.json` 的 `episode_exclusions` 统计被过滤的轨迹数，按 `episodes.jsonl` 的 `exclusion_reason` 和 `other_grasps` 核查物体、观测帧号及证据类型。原始 HDF5 不变。

回溯规则不等同于精确的尝试分割，未明显退离或开夹的重试仍可能相连。自动标签是规则支持的弱标签，不是人工确认的意图。`label_weight` 默认为 approach/pregrasp 1.0、grasp 0.5；这是可调整的训练权重，不是正确概率。默认距离阈值的单位是米，可通过 `--help` 查看 `--args.label.*` 参数。

## 早期窗口如何进入训练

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

有 K 个训练支持的目标时，普通窗口生成 1 个匹配样本、K−1 个不匹配样本及 K−1 个 `instruction_swap` 对。`target_selection` 只针对实际通过运动检查的竞争对象换指令和跨轨迹配对。普通阶段的跨轨迹负例优先同初态、相同开闭状态、接近的末端位置与物体布局。一个候选每被选用一次，距离排序代价增加 15 mm，减少反复使用最近邻。默认每个正窗口最多 2 个跨轨迹负例，可用 `--args.max_cross_negatives` 调整。配对在离线阶段固定。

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

这些文件仅存索引和标注，不复制图像/动作。`selected_for_training` 表示通过阶段限额的候选；实际参与训练的样本以 `matches.jsonl` 为准，因为还要满足训练类别覆盖要求。超时、含混、异常或未确认 pick 不会自动变成负样本。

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

现有 **50 个初态 × 2 次重复 = 100 条轨迹** 可先用于走通第一轮。默认对应 35/5/10 个初态组，约 70/10/20 条轨迹；实际有效数量取决于 pick 和窗口筛选。这里的 100 条是小规模试验起点，不是保证效果的样本量结论。训练类别的“两条轨迹”阈值只是纳入机制，不能视为足够的学习样本。

先看筛选后的各类轨迹和初态覆盖，再补采稀缺行为；不必让一个 prompt 覆盖全部 6 个目标。优先在已划入 train 的初态上补重复或换采集指令，不动留出的初态。合并时带上原文件，使用相同配置与种子；只增加既有初态组的重复轨迹不会改变划分。**增加新的初态组会重新分配组，因此不要在已开始实验后无记录地改变组集合。** 同一轨迹切出的窗口不算新增独立 rollout。

## 验证

```bash
python -m unittest eval.test_build_pick_preferences eval.test_pick_window_labels eval.test_pick_target_selection eval.test_pick_preference_pairs eval.test_pick_preference_dataset eval.test_pick_action_windows
```

测试使用临时 HDF5 和合成几何证据，不依赖模型/GPU。真实数据上的自动标签质量仍应通过抽查确认。
