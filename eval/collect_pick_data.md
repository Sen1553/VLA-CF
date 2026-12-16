# LIBERO-CF pick 数据采集

`collect_pick_data.py` 复用 `main_cf.py` 的 WebSocket 协议、服务端元数据检查和观测预处理。运行在原来可以执行 `main_cf.py` 的环境中，额外需要 `h5py`。无需改动模型服务端。

## 先采 Object04

先启动已有的模型服务，在仓库根目录执行以下命令。`task_ids` 从 **0** 开始，Object04 对应 **3**，Object09 对应 **8**。

```bash
python eval/collect_pick_data.py --args.task_ids 3 --args.num_init_states 10 --args.repeats_per_init 3 --args.port 8000 --args.output_path datasets/libero_cf_pick/object04_pilot.hdf5
```

这会对初态 0–9 各运行 3 次，共 30 条自然 rollout。环境 seed 固定；重复推理是否产生不同动作取决于服务端采样，客户端不会控制或伪造模型噪声。现有 π0.5 服务可以继续使用；可以加 `--args.expected_modality vision_language` 检查服务端报告的模态。

明确选择初态，或同时收集两个任务：

```bash
python eval/collect_pick_data.py --args.task_ids 3 8 --args.init_state_ids 0 1 2 --args.repeats_per_init 2 --args.output_path datasets/libero_cf_pick/object04_09_pilot.hdf5
```

输出文件不能已存在，以免覆盖数据。不指定 `output_path` 时，自动写入 `datasets/libero_cf_pick/<model_name>/<suite>-<UTC时间>.hdf5`。

### 可选的低负载采集

有过整机卡死时，参考[单批采集命令](collect_pick_three_suites.md#ubuntu-曾卡死时先单独试一小批)。单独调用 Python 也可加 `--args.low_load`。此选项会在每次策略查询前等 250 毫秒，并在轨迹抛出异常时停止整批。仿真时间、每次查询实际执行的步数、首次抓取判据和 HDF5 字段保持原样。仅加此选项不会自动分片或更改视频选项。

Linux 上在采集启动、任务启动、轨迹重置和策略查询前还会读取 [内核异常标记](https://docs.kernel.org/admin-guide/tainted-kernels.html) 与 [MemAvailable](https://docs.kernel.org/filesystems/proc.html)。本次启动已记录 Oops/BUG（bit 7）或可用主存低于预留量（总内存的 10%，上限 8 GiB）时主动停止。预留量是保守的运行设置。检查不覆盖显存，也无法在内核或底层驱动已阻塞时强制恢复。

共享的 `ControlEnv.reset()` 仅对随机摆放失败重试，最多尝试 10 次。其他异常和 Ctrl+C 直接传给调用方。此修复也适用于常规模式。

### 可选的主视角核查视频

添加 **`--args.save_video`**，每条轨迹另外导出一个主视角 MP4；默认关闭。视频放在 HDF5 旁边的 `<文件名去扩展名>_videos/` 文件夹中，例如：

```bash
python eval/collect_pick_data.py --args.task_ids 3 --args.num_init_states 10 --args.repeats_per_init 3 --args.save_video --args.output_path datasets/libero_cf_pick/object04_pilot.hdf5
```

```text
datasets/libero_cf_pick/
├── object04_pilot.hdf5
└── object04_pilot_videos/
    ├── demo_0.mp4
    ├── demo_1.mp4
    └── ...
```

视频名称对应 HDF5 的 `data/demo_N`。内容取自已保存的主相机 `image`，包括初始帧和最终帧，帧率使用环境 `control_freq`（默认 20 FPS）。MP4 独立保存在文件夹中；HDF5 原有的两路训练图像继续保留。

**补导旧数据的 MP4**。待采集进程退出，在 LIBERO 采集环境中运行以下命令。无需启动 π0.5 或仿真。低负载分批脚本已在每批成功后自动执行此步骤。

```bash
python eval/inspect_pick_data.py \
  --args.hdf5_path datasets/libero_cf_pick/multi_pick_01/spatial.hdf5 \
  --args.export_videos
```

离线导出以只读方式打开 HDF5，逐条处理 `status=complete` 的轨迹，包含正常结束的超时。可加 `--args.demo demo_0` 只导出一条。已有非空同名 MP4 会跳过，不校验其内容。如需重新导出到其他目录，添加 `--args.output_dir 新目录`。遇到缺帧或编码错误，程序会在结尾列出失败项，排除问题后可重复执行。视频导出不会修改 HDF5 的状态或训练索引。

在采集时直接使用 `--args.save_video` 还会导出发生错误前已记录的画面，跳过零帧轨迹。视频导出失败会记录日志，采集数据和 pick 标注不受影响。两种方法都使用仓库已有的 `imageio`、`imageio-ffmpeg` 依赖。

如确需改变**采集指令**，必须同时显式指定其目标物体，且一次只选择一个任务。例如在 Object04 的原场景采 BBQ：

```bash
python eval/collect_pick_data.py --args.task_ids 3 --args.num_init_states 10 --args.prompt_override "pick up the bbq sauce and place it in the basket" --args.requested_object_id bbq_sauce_1
```

只为后续构造正负样本时，无需重新采集或覆盖原指令；在训练数据处理阶段另建 `scoring_prompt`、`match_label`。默认目标来自 `conditions/metadata` 的 `following_condition`，不会误用旧训练目标或 `obj_of_interest`。

目前支持有明确候选元数据的 `libero_cf_object`、`libero_cf_spatial`、`libero_cf_ood`。其他 suite 会在启动采集前报错。

## 从哪里开始、在哪里停止

1. 恢复选定初态，执行与 `main_cf.py` 相同的 10 步等待；等待动作不属于模型轨迹，数量记在运行配置中。
2. 保存稳定后的初始观测，再开始执行模型动作；所有动作（包括 no-op）均保存。
3. 每个控制步后，检查 **所有 movable objects**，包括可能被错误抓起的容器；不只检查指令目标。
4. 使用下面两条分支的 **OR** 判断；首次确认唯一物体或出现歧义时即锁存事件。默认立即结束轨迹；启用下述选项时，唯一 pick 确认后执行完当前 query 原计划的动作前缀再结束。判断不要求抓到指令目标，错误物体同样收录。

### 可选：pick 后执行完当前轮的 5 步

添加 **`--args.finish_query_after_pick`**，例如：

```bash
python eval/collect_pick_data.py --args.task_ids 3 --args.num_init_states 10 --args.repeats_per_init 3 --args.finish_query_after_pick --args.save_video --args.output_path datasets/libero_cf_pick/object04_query_complete.hdf5
```

默认 `replan_steps=5` 时，若本轮执行到第 2 步确认 pick，继续执行**同一次模型提议的第 3、4、5 步**后结束。不会再次调用模型，也不会为了补齐而使用零动作；完整 10 步 proposal 的第 6–10 步仍不执行。一般规则是完成 `min(replan_steps, proposal长度)` 步。默认最多额外执行 4 步，在 20 Hz 下为 0.20 秒。

原有“检测即停”模式仍为默认。`ambiguous_pick`、环境 `done`、`max_steps`、报错或中断仍及时停止，因此此选项不保证所有末段都恰好 5 步。已有 HDF5 的未执行动作不能事后当成真实数据补入。

完成查询模式会记录少量 **post-pick** 动作。首次 pick 的对象、触发方式和帧号一旦记录便不再覆盖；即使尾段发生掉落，也不改写首次抓取对象。`pick_valid` 表示曾确认首次 pick，不能解释为最后一帧仍握住物体。抓取质量、尾段阶段等需根据保存的逐帧证据另外标注。

每条新轨迹额外记录：

| 属性 | 含义 |
|---|---|
| `first_pick_observation_index` | 首次唯一 pick 的已提交观测索引；未确认时为 `-1` |
| `first_picked_object_id`、`first_pick_trigger` | 首次事件对象及触发方式，尾段报错/中断后仍保留 |
| `pick_end_observation_index` | 有效 pick 的事件索引，与 `first_pick_observation_index` 相同；不再假设是轨迹最后一帧 |
| `episode_end_observation_index` | 实际保存的最后观测索引；没有观测时为 `-1` |
| `post_pick_steps` | 首次 pick 之后实际提交保存的动作数 |
| `pick_tail_stop_reason` | `immediate` / `query_complete` / `env_done` / `max_steps` / `error` / `interrupted`；无首次事件时为空 |

每个 query 另有 `planned_execution_steps`，与实际 `executed_steps` 分别记录。正常 pick 后因 `done` 或步数上限停止时仍保留 `end_reason=pick_complete`，具体尾段结束原因看 `pick_tail_stop_reason`；尾段错误/中断仍标为异常轨迹，`pick_valid=false`，默认不进入训练候选，首次事件证据保留在 `first_*` 属性中。文件属性 `collection_stop_mode` 区分两种采集模式；检测器规则没有改变。

### pick 检测规则

原来的 **contact 分支**保持不变：同一物体的双指夹持接触为真、相对等待后初始高度抬升至少 **3 cm**、距离末端不超过 **20 cm**，连续满足 **5 次动作后的检查**。

新增 **co-motion 分支**默认开启（`enable_co_motion=True`），不要求双指接触标志为真。对同一物体，最近 **5 个连续动作后观测**必须都满足：刚执行的夹爪命令为正、相对同一初始高度抬升至少 **3 cm**、距离末端不超过 **12 cm**。同时，该窗口内还必须满足：

- 物体在末端局部坐标系中的相对位置漂移不超过 **5 mm**。每帧用 xyzw 末端四元数得到旋转矩阵 `R_i`，按行向量计算 `r_i = (object_pos_i - eef_pos_i) @ R_i`；漂移为 `max_i ||r_i - r_0||_2`，不是逐轴极差或相邻帧位移。
- 物体与末端各自的世界坐标 z，**窗口末值减首值均至少为 1 cm**。高度上下振荡的极差不能替代净上升。

5 个动作后观测跨越 **4 个时间间隔**，默认 20 Hz 时窗口跨度为 0.20 秒。正夹爪命令只表示“命令闭夹”，不证明夹爪实际闭合或物体已被夹住。co-motion 是补充的运动学启发式，不能视为物理抓握证明。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `--args.lift_height` | `0.03` m | 两分支共享的初始高度抬升阈值 |
| `--args.stable_steps` | `5` | contact 分支连续满足次数 |
| `--args.max_eef_distance` | `0.20` m | contact 分支距离上限 |
| `--args.co_motion_steps` | `5` | co-motion 连续动作后观测数，至少为 2 |
| `--args.co_motion_max_eef_distance` | `0.12` m | co-motion 分支距离上限 |
| `--args.co_motion_max_relative_drift` | `0.005` m | 末端局部相对位置最大漂移 |
| `--args.co_motion_min_rise` | `0.01` m | 窗口内物体、末端各自净上升下限 |

使用 `--args.no-enable_co_motion` 可关闭补充分支，只使用原 contact 规则，例如：

```bash
python eval/collect_pick_data.py --args.task_ids 3 --args.no-enable_co_motion --args.output_path datasets/libero_cf_pick/object04_contact_only.hdf5
```

两个分支按物体合并候选：contact 与 co-motion 指向同一物体时记录 `both`；指向不同物体时记为 `ambiguous_pick`，不会按分支优先级选一个。另一个当前满足 contact 接触、抬升和距离条件的物体，即使尚未累计够 5 次，也会使已确认的事件产生歧义。首次事件不会被后续抓到的物体覆盖。

所有物体和轨迹共用同一组参数，没有按单条 demo 特殊拟合。两分支仍共用等待后的初始高度，尚未解决物体倒伏后高度基准变化；co-motion 的净上升条件也可能漏掉慢抬或保持不动。两分支均可能把仍受支撑的物体计入，不证明已经离台、以后不会掉落或完成 place。可通过双视角帧和保存的分支证据核查每次触发。

| `end_reason` | 含义 | `pick_valid` |
|---|---|---|
| `pick_complete` | 唯一物体通过 contact 或 co-motion 判据，目标物体和错误物体都收录 | true |
| `ambiguous_pick` | 已有确认候选，但合并两分支后存在多个物体候选 | false |
| `no_pick_timeout` | 达到步数上限，尚未确认稳定抓起 | false |
| `env_done_before_pick` | 环境先结束，未检测到稳定 pick | false |
| `invalid_initial` | 等待期间环境已经结束 | false |
| `error` / `interrupted` | 推理、仿真、记录异常或用户中断 | false |

诊断轨迹也写入同一个文件，以便检查采集偏差；构造有效 pick 偏好样本时首先筛选 `pick_valid=true`。所有终止类型均不伪造完整 pick-and-place 的成功或失败标签。

## HDF5 结构与时间对齐

每个文件是一次运行，每条轨迹位于 `data/demo_0`、`data/demo_1` 等组中。设实际执行动作数为 `T`，可移动物体数为 `N`：

| 相对 demo 组的路径 | 形状/内容 |
|---|---|
| `image` | `(T+1,224,224,3)`，uint8，主相机 RGB |
| `wrist_image` | `(T+1,224,224,3)`，uint8，腕部相机 RGB |
| `state` | `(T+1,8)`，末端 xyz + axis-angle + 两指 qpos，即 proprio |
| `actions` | `(T,7)`，实际送入环境的 OSC_POSE 控制命令 |
| `obs/agentview_rgb`、`obs/eye_in_hand_rgb` | 上述两路图像的硬链接，沿用现有 LIBERO HDF5 字段，无重复存储 |
| `obs/ee_states`、`obs/ee_pos`、`obs/ee_ori` | 末端 6D 状态、位置、轴角 |
| `obs/eef_quat`、`obs/gripper_states`、`obs/joint_states` | 原始末端 xyzw 四元数、夹爪与关节位置 |
| `states` | `(T+1,D)`，MuJoCo flattened state |
| `robot_states` | `(T+1,9)`，LIBERO 的夹爪 qpos + xyz + xyzw 四元数，**不同于 8D `state`** |
| `sim_time` | `(T+1,)`，仿真时间 |
| `rewards`、`dones` | `(T,)`，环境原始返回值，不将 pick 截断伪装成环境任务成功 |
| `object_names` | `(N,)`，各列对应的物体 ID |
| `label_evidence/object_positions`、`object_quaternions_wxyz` | `(T+1,N,3/4)`，oracle 物体位姿 |
| `label_evidence/grasp_contact`、`lift_height`、`eef_distance`、`stable_count` | `(T+1,N)`；`stable_count` 仍只累计原 contact 分支条件 |
| `label_evidence/contact_valid` | `(T+1,N)`，contact 分支连续计数已达到阈值 |
| `label_evidence/co_motion_candidate_count`、`co_motion_valid` | `(T+1,N)`，分别为连续满足闭夹命令/抬升/距离的次数、完整 co-motion 判据结果 |
| `label_evidence/co_motion_relative_drift`、`co_motion_object_rise` | `(T+1,N)`，窗口内局部相对漂移、物体净上升，单位 m |
| `label_evidence/co_motion_eef_rise` | `(T+1,)`，窗口内末端世界坐标 z 的净上升，单位 m |
| `label_evidence/co_motion_window_ready` | `(T+1,)`，是否已有完整窗口；本身不代表通过判据 |
| `label_evidence/gripper_command_valid`、`gripper_close_command` | `(T+1,)`，是否有入站命令、该命令是否为正；不表示实测闭合状态 |
| `policy_queries/query_000000/actions` | 本次推理完整 `(H,7)` 动作块；属性包含起始观测索引、计划执行步数与实际执行步数 |
| `policy_query_id`、`policy_query_step` | `(T,)`，每条已执行动作来自哪次推理及块内哪一步 |
| `source_init_state` | 初态文件中选出的原始状态；`states[0]` 是等待后的状态 |

图像执行与 `main_cf.py` 相同的双轴翻转、resize/pad 后再保存，默认保存模型看到的 224 像素输入，而非 256 像素原始渲染。尺寸可配置；腕部字段沿用仓库中的单数 **`wrist_image`**。

**`actions[t]` 对应 `image[t] / wrist_image[t] / state[t]`，执行后的观测位于 `[t+1]`。** 因此这是有明确转移对齐的新 schema，不能当作官方等长 HDF5 直接喂给旧转换器；训练当前动作窗口时使用 `observations[:-1]`，末帧单独作为下一观测。完整提议 chunk 的未执行后缀不能当成真实执行轨迹，也不能直接继承该 rollout 的终点标签。

demo 属性包含 `scene_id`、`task_id`、`task_key`、`init_state_id`、`repeat_id`、`collection_prompt`、`requested_object_id`、`actual_picked_object_id`、`pick_valid`、`pick_matches_prompt`、`pick_trigger`、结束原因、XML、BDDL 和控制器配置。

- `pick_matches_prompt`: `1` 为抓对，`0` 为抓错，`-1` 为未确认稳定 pick；抓错样本仍是有效 pick。
- `pick_trigger`: 有效 pick 为 `contact`、`co_motion` 或 `both`；未成功确认（包括 ambiguous）为空字符串。
- 新证据与观测保持 T+1 对齐：`gripper_close_command[t+1]` 描述刚执行的 `actions[t,6] > 0`。初始观测没有入站动作，`gripper_command_valid=False`、`gripper_close_command=False`、`co_motion_window_ready=False`，新增计数/漂移/净上升初始化为 0。窗口未就绪时的部分统计不能当作通过判据。
- 文件 `schema_version` 仍为 `libero_cf_pick_v1`，新增字段保持兼容；`detector_version` 升级为 `contact_or_co_motion_hold_v2`。旧文件通常没有 `pick_trigger` 和 co-motion 证据，查看器显示未记录/不可用，不补写标签或修改旧 HDF5。比较数据时应同时核对检测器版本和 `config_json` 参数。
- `scene_id` 使用显式映射的原任务场景；`task_key` 保留本次 CF 任务。`split_group_id` 由原场景与源初态 hash 组成；所有重复 rollout、重标指令及切片应随同一组划分，避免跨训练/验证集合。
- `states` 不包含完整 controller/RNG 内部状态，不能直接视为可精确分支重放的完整 checkpoint。
- Oracle 位姿和接触仅用于标注/诊断；正常 Scorer 输入保持图像、proprio、动作和指令。
- 文件逐步写入并 flush。出现异常时保留已完成的对齐前缀，标记 `error`；若一次 `env.step` 成功而随后观测记录失败，`num_env_steps` 可大于 `num_samples`，不能将该轨迹当作完整成功样本。进程被强杀时 `status=collecting` 的组不可用于训练。

## 提取实际执行的 5 步候选窗口

采集端的 `replan_steps` 已默认为 **5**：模型仍提议 10 步，每轮通常执行前 5 步再重新推理。无需修改模型的 `action_horizon`，也无需删除 HDF5 中完整的 proposal 或重新采集已有数据。

使用 `pick_action_windows.py` 离线构建候选索引，不加载模型或仿真：

```bash
python eval/pick_action_windows.py --args.hdf5_path datasets/libero_cf_pick/object04_pilot.hdf5
```

另存 JSONL 索引（不会复制图像、动作，也不会修改原 HDF5；输出文件须不存在）：

```bash
python eval/pick_action_windows.py --args.hdf5_path datasets/libero_cf_pick/object04_pilot.hdf5 --args.output_path datasets/libero_cf_pick/object04_pilot_windows5.jsonl
```

默认只处理 `status=complete`、`end_reason=pick_complete`、`pick_valid=true` 且有实际抓取对象的轨迹，**包括有效抓错的轨迹**。对每次 query，仅接收 `executed_steps == 5` 的窗口，末尾不足 5 步的 query 跳过。工具校验已提交长度、逐步 query ID / step 映射，以及实际动作与 proposal 前缀的一致性；对齐损坏时报错。

假设某次 query 的 `observation_index=20`，样本输入是：

```text
image[20], wrist_image[20], state[20], actions[20:25]
```

使用该次推理**开始时**的观测，不使用 `image[25]` 等未来观测，也不拼接下一次 query 的动作来凑 10 步。`--args.window_length` 默认为 5，要求与 query 的实际执行步数完全相等，而非任意滑窗长度。

训练读取示例（在仓库根目录运行）：

```python
import h5py
from eval.pick_action_windows import build_window_index, load_window

path = "datasets/libero_cf_pick/object04_pilot.hdf5"
records, counts = build_window_index(path)
record = records[0]
with h5py.File(path, "r") as f:
    sample = load_window(f["data/" + record["trajectory_id"]],
                         record["policy_query_id"], record["window_length"])
# sample: image (224,224,3), wrist_image (224,224,3), state (8,), actions (5,7)
# 图像尺寸以采集配置为准；不再次翻转、缩放动作或偷偷改变 dtype。
```

这些是**未标注的候选窗口**。索引保留原始 `collection_prompt`、来源、`split_group_id` 和明确命名的 `trajectory_picked_object_id`；`window_target_object`、`scoring_prompt`、`match_label` 初始为 `null`，`label_status=unreviewed`。还记录首次 pick 帧、实际轨迹结束帧和 `post_pick_steps`；旧文件的首次 pick 帧从 `pick_end_observation_index` 读取。启用完成查询模式时，最后一个完整窗口可能跨越首次 pick 时刻，包含少量 post-pick 动作。先按 `split_group_id` 分组划分训练/验证，再做操作阶段筛选、尝试归因和指令重标。不能把轨迹首次抓取结果直接当成全部窗口的标签。JSONL 的 `source_file` 为生成时的绝对路径；跨机器移动数据后需更新路径或在目标机器重建索引。

## 自动构造偏好训练索引

采集完成后，运行 `eval/build_pick_preferences.py` 即可直接从 HDF5 完成按初态划分、保守窗口标注、换指令及跨轨迹配对，无需先单独导出候选窗口。原 HDF5 保持只读。具体命令、标签边界和训练读取方式见 [离线偏好数据处理说明](build_pick_preferences.md)。

## 读取和查看 HDF5

独立脚本 `eval/inspect_pick_data.py` 只读打开文件，不需要启动 π0.5、LIBERO 或 MuJoCo。

查看运行信息、轨迹列表、结束原因和实际抓取对象分布：

```bash
python eval/inspect_pick_data.py --args.hdf5_path datasets/libero_cf_pick/object04_pilot.hdf5
```

默认最多列出 50 条轨迹，可加 `--args.list_limit 0` 列出全部。统计从每条轨迹属性重新计算；未确认 pick 的样本不会误算成抓错。

查看指定轨迹的字段、属性、末帧 proprio 和抓取证据，并导出双视角预览图：

```bash
python eval/inspect_pick_data.py --args.hdf5_path datasets/libero_cf_pick/object04_pilot.hdf5 --args.demo demo_0 --args.preview
```

默认预览保存为 `datasets/libero_cf_pick/object04_pilot_preview/demo_0_overview.png`。左列是主视角，右列是腕部视角，均匀采样 6 帧并包含首末帧。可用 `--args.output_dir` 指定预览目录；无需图形桌面，生成后直接打开 PNG 即可。读取仅需 `h5py`、`numpy`、`tyro`，导出图片额外使用已有的 `Pillow`。

查看第 20 帧的状态、从这一帧开始的最多 5 个已执行动作，并单独导出该帧的双视角图片：

```bash
python eval/inspect_pick_data.py --args.hdf5_path datasets/libero_cf_pick/object04_pilot.hdf5 --args.demo demo_0 --args.frame 20 --args.window_length 5 --args.preview --args.preview_frames 1
```

`frame` 是观测索引，默认 `-1` 选择最后一帧。末帧通常只有到达这一帧的动作，没有从这一帧出发的动作；脚本会明确区分 incoming/outgoing。多帧预览还会包含指定的 `frame`，因此采样 6 帧时最多可显示 7 帧。

如保存中断导致数据集实际长度与已提交计数不同，脚本会提示并只查看已提交、可读取的部分。零观测轨迹仍可查看属性和字段，但会跳过图片。`state`、`robot_states`、`states` 和模型完整动作块会分别标明含义。概览展示 `detector_version` 和有效 pick 的 `pick_trigger` 分布；帧详情分别展示逐物体 contact/co-motion 证据与窗口、入站命令标志，旧文件缺失的新字段会标为不可用。

## 本地验证

```bash
python -m unittest eval.test_collect_pick_data eval.test_pick_comotion eval.test_collect_pick_entrypoint eval.test_inspect_pick_data -v
```

测试使用模拟的 env/client 和真实 HDF5 写读，不需要模型权重、MuJoCo 或 GPU。实际抓取检测阈值仍需在你的 LIBERO 运行环境中验证。
