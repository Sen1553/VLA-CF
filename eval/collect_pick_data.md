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

有观测帧的超时、错误轨迹也会导出已保存的部分，便于核查；没有记录到图像的轨迹跳过。视频导出失败会记录日志，采集数据和 pick 标注不受影响。使用仓库已有的 `imageio`、`imageio-ffmpeg` 依赖。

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
4. 同一物体同时满足双指夹持接触、相对稳定初始高度抬升至少 **3 cm**、离末端不超过 **20 cm**，并连续保持 **5 个控制步**，结束本条轨迹。默认 20 Hz 下保持时间约 0.25 秒。最终观测也保存。

参数为 `--args.lift_height`、`--args.stable_steps`、`--args.max_eef_distance`。这是待实际小样本校准的 pick 判据：它仍可能把夹住后翻起、但仍接触支撑面的物体计入。建议先人工回看 HDF5 中的双视角帧并检查 `label_evidence`，再扩大采集。此版本不声称已完成离台检测或 place 能力验证。

| `end_reason` | 含义 | `pick_valid` |
|---|---|---|
| `pick_complete` | 唯一物体稳定抓起，目标物体和错误物体都收录 | true |
| `ambiguous_pick` | 已出现稳定候选，但同时夹起多个物体，身份不唯一 | false |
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
| `label_evidence/grasp_contact`、`lift_height`、`eef_distance`、`stable_count` | `(T+1,N)`，逐物体 pick 检测证据 |
| `policy_queries/query_000000/actions` | 本次推理完整 `(H,7)` 动作块；属性包含起始观测索引与实际执行步数 |
| `policy_query_id`、`policy_query_step` | `(T,)`，每条已执行动作来自哪次推理及块内哪一步 |
| `source_init_state` | 初态文件中选出的原始状态；`states[0]` 是等待后的状态 |

图像执行与 `main_cf.py` 相同的双轴翻转、resize/pad 后再保存，默认保存模型看到的 224 像素输入，而非 256 像素原始渲染。尺寸可配置；腕部字段沿用仓库中的单数 **`wrist_image`**。

**`actions[t]` 对应 `image[t] / wrist_image[t] / state[t]`，执行后的观测位于 `[t+1]`。** 因此这是有明确转移对齐的新 schema，不能当作官方等长 HDF5 直接喂给旧转换器；训练当前动作窗口时使用 `observations[:-1]`，末帧单独作为下一观测。完整提议 chunk 的未执行后缀不能当成真实执行轨迹，也不能直接继承该 rollout 的终点标签。

demo 属性包含 `scene_id`、`task_id`、`task_key`、`init_state_id`、`repeat_id`、`collection_prompt`、`requested_object_id`、`actual_picked_object_id`、`pick_valid`、`pick_matches_prompt`、结束原因、XML、BDDL 和控制器配置。

- `pick_matches_prompt`: `1` 为抓对，`0` 为抓错，`-1` 为未确认稳定 pick；抓错样本仍是有效 pick。
- `scene_id` 使用显式映射的原任务场景；`task_key` 保留本次 CF 任务。`split_group_id` 由原场景与源初态 hash 组成；所有重复 rollout、重标指令及切片应随同一组划分，避免跨训练/验证集合。
- `states` 不包含完整 controller/RNG 内部状态，不能直接视为可精确分支重放的完整 checkpoint。
- Oracle 位姿和接触仅用于标注/诊断；正常 Scorer 输入保持图像、proprio、动作和指令。
- 文件逐步写入并 flush。出现异常时保留已完成的对齐前缀，标记 `error`；若一次 `env.step` 成功而随后观测记录失败，`num_env_steps` 可大于 `num_samples`，不能将该轨迹当作完整成功样本。进程被强杀时 `status=collecting` 的组不可用于训练。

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

如保存中断导致数据集实际长度与已提交计数不同，脚本会提示并只查看已提交、可读取的部分。零观测轨迹仍可查看属性和字段，但会跳过图片。`state`、`robot_states`、`states` 和模型完整动作块会分别标明含义。

## 本地验证

```bash
python -m unittest eval.test_collect_pick_data eval.test_collect_pick_entrypoint eval.test_inspect_pick_data -v
```

测试使用模拟的 env/client 和真实 HDF5 写读，不需要模型权重、MuJoCo 或 GPU。实际抓取检测阈值仍需在你的 LIBERO 运行环境中验证。
