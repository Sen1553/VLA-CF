# 离线构造 pick 偏好数据

入口是 `eval/build_pick_preferences.py`。它读取 `collect_pick_data.py` 生成的 HDF5，自动完成初态分组划分、窗口筛选、目标弱标注和偏好配对。不需要加载 π0.5、启动模型服务或运行仿真，也不会修改原 HDF5。

## 运行

在仓库根目录运行（Python 3.8+，使用采集环境已有的 `numpy`、`h5py`、`tyro`）：

```bash
python eval/build_pick_preferences.py --args.hdf5_path datasets/libero_cf_pick/object04_whole_complete.hdf5 --args.output_dir datasets/libero_cf_pick/object04_whole_preferences
```

输出目录必须尚不存在，避免覆盖已有划分或标注。重新试验规则时另选目录。无需先运行 `pick_action_windows.py` 或 `inspect_pick_data.py`；入口会直接调用窗口提取逻辑。

合并多次采集的 HDF5 可以追加 `--args.additional_hdf5_paths path/to/supplement.hdf5`。相同 `split_group_id` 的重复轨迹始终进入同一集合。完全重复的路径或文件内容会被拒绝。原始 HDF5 和偏好目录需要一起保存；索引使用相对路径，保持目录相对关系即可跨机器移动。

当前指令生成器适用于 Object04 这类 `in <物体> basket_1_contain_region` 任务。合法目标来自每条轨迹的 `task_spec_json.conditions`；遇到其他关系或无法唯一命名的同类物体会报错，不会猜测空间指令。

## 处理步骤

1. **按初态划分。** 使用 `split_group_id`，默认每个场景按初态数划分 70% train、10% validation、其余 test，随机种子 7。相同初态的重复 rollout、所有窗口和重标指令都随原组划分。
2. **提取候选窗口。** 仅取已完成且确认有效 pick 的轨迹，包括抓错目标的轨迹。每个窗口是一次 query 实际执行的完整 5 步。短 query 跳过，不补零、不接入未执行 proposal。时间对齐损坏会报错。
3. **保守目标归因。** 以记录的首次有效 pick 为锚点，结合末端和物体位置、接触、夹爪命令及物体运动，回溯最近一段规则支持的尝试。共同起始动作、目标不明确、涉及其他物体等窗口弃权，不直接继承整条轨迹的最终对象。
4. **检查完成 query 的尾段。** 窗口跨过首次 pick 时，额外要求后续仍闭夹、物体保持抬升且稳定跟随末端。掉落或明显相对滑动的尾段弃权。旧文件回退使用 `pick_end_observation_index`；不会重写旧检测结果。
5. **限制长轨迹权重。** 标注阶段分为 `approach`、`pregrasp`、`grasp`；默认每条轨迹每阶段最多均匀选 4 个窗口，避免复杂长轨迹产生过多重复样本。`--args.max_windows_per_trajectory_phase 0` 可保留全部。
6. **确定类别并配对。** 只将训练集中至少有 2 条已筛选轨迹支持的物体纳入主要类别。验证/测试结果不参与扩展类别；未覆盖的其余合法目标不作为“永远为负”的指令加入训练。

回溯规则不等同于精确的尝试分割，未明显退离或开夹的重试仍可能相连。自动标签是规则支持的弱标签，不是人工确认的意图。`label_weight` 默认为 approach/pregrasp 1.0、grasp 0.5；这是可调整的训练权重，不是正确概率。默认距离阈值的单位是米，可通过 `--help` 查看 `--args.label.*` 参数。

## 正负样本的含义

假设训练集实际覆盖 salad 和 BBQ，窗口 W 的可靠目标为 BBQ：

- 匹配样本：W + “pick up the bbq sauce and place it in the basket”，`match_label=1`。
- 不匹配样本：W + “pick up the salad dressing and place it in the basket”，`match_label=0`。
- `instruction_swap`：上述两个样本组成一对，观测和动作完全相同，指令不同。
- `cross_trajectory`：固定 BBQ 指令，W 优于另一条 salad 轨迹的同阶段窗口；两侧分别使用自己的观测和动作。
- `same_context_action`：跨轨迹配对若还具有相同初态组、记录历史和当前上下文哈希，则单独标记。它只表示所记录的上下文相等，不代表完整控制器/RNG 状态已得到证明；没有这类配对也能运行第一版流程。

有 K 个训练支持的目标时，每个支持窗口生成 1 个匹配样本、K−1 个不匹配样本及 K−1 个 `instruction_swap` 对。跨轨迹负例默认每个正窗口最多 2 个，从同场景、同划分、同阶段的其他目标轨迹抽取，避免完整笛卡尔积。`--args.max_cross_negatives` 可调整数量；种子控制可复现采样，本脚本不在训练 epoch 内动态轮换。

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

dataset = PreferenceDataset("datasets/libero_cf_pick/object04_whole_preferences")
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

此处实现的是数据准备和读取接口，没有启动 Scorer 训练或 flow guidance。

## Object04 第一轮采多少

现有 **50 个初态 × 2 次重复 = 100 条轨迹** 可先用于走通第一轮。默认对应 35/5/10 个初态组，约 70/10/20 条轨迹；实际有效数量取决于 pick 和窗口筛选。这里的 100 条是小规模试验起点，不是保证效果的样本量结论。训练类别的“两条轨迹”阈值只是纳入机制，不能视为足够的学习样本。

先看筛选后的各类轨迹和初态覆盖，再补采稀缺行为；不必让一个 prompt 覆盖全部 6 个目标。优先在已划入 train 的初态上补重复或换采集指令，不动留出的初态。合并时带上原文件，使用相同配置与种子；只增加既有初态组的重复轨迹不会改变划分。**增加新的初态组会重新分配组，因此不要在已开始实验后无记录地改变组集合。** 同一轨迹切出的窗口不算新增独立 rollout。

## 验证

```bash
python -m unittest eval.test_build_pick_preferences eval.test_pick_window_labels eval.test_pick_preference_pairs eval.test_pick_preference_dataset eval.test_pick_action_windows
```

测试使用临时 HDF5 和合成几何证据，不依赖模型/GPU。真实数据上的自动标签质量仍应通过抽查确认。
