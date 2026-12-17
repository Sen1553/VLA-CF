# 用 VLM 比较同一动作窗口的两条指令

从 V2 的 `windows.jsonl` 读取完整执行的 5 步窗口，使用 VLM 判断 A、B 哪条指令的抓取目标从这段运动中获益更多。标注器可以看前后画面。Scorer 仍然只用起始双视角、评价指令和这一窗的 5 步实际动作。使用 `--state-mode none` 训练时不输入本体状态。

整个流程分为 `plan`、`label`、`build` 三步。**只有 label 会将场景物体清单、两条候选指令、相对帧序号、双视角 JPEG 和启用的物体编号参考图发送至你配置的服务，可能计费。** 先核查预览和请求数。不要把 API 密钥写进代码、计划文件、终端历史或聊天。

## 1. 本地准备试验

在 Ubuntu 仓库根目录用采集环境执行。依赖 `numpy`、`h5py`、`Pillow` 和 Python 3.8+，无需启动 π0.5、仿真器或安装某家服务的 SDK。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source libero-cf-3820/bin/activate

ROOT=datasets/libero_cf_pick
V2="$ROOT/window_review_v2"
PILOT="$ROOT/vlm_scene_v1"
```

保留采集时生成的 HDF5 和 `window_review_v2` 索引，在 Ubuntu 执行以下三条命令。已有的 `vlm_pilot_v1` 和 `vlm_marked_v1` 计划会保留原来的请求内容。要使用新增的清单，请用新目录重新执行 plan。每次 plan 都需要一个尚不存在的工作目录，不必重采或重建 V2。新计划不会复用旧版投票。

```bash
python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/object" --tasks 4 \
  --work-dir "$PILOT/object" --mark-candidates --start-control

python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/ood" --tasks 5 \
  --work-dir "$PILOT/ood" --mark-candidates --start-control

python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/spatial" --tasks 3 10 \
  --work-dir "$PILOT/spatial" --mark-candidates --start-control
```

`--tasks` 使用从 1 开始的 BDDL 任务编号，例如 Object 04 填 4。省略时处理该目录中符合条件的所有任务。打开 `$PILOT/object/preview.html` 核对编号和指令。跨机器查看时一同复制同级 `frames/` 目录。

### 场景清单和编号图

每次独立请求的第一段用户内容是场景物体及固定设施的名称和数量，随后是 A、B 指令、可选的编号图和原始双视角画面。清单自动生成，不增加请求次数，增加少量输入文本。多帧、首帧对照和 A/B 换序共用同一份清单。清单只提供识别线索，物体可能被遮挡或位于画面外。

例如 OOD 05 的清单包含 2 个黑碗、1 个饼干盒、1 个杯子和 1 个盘子，固定设施包括桌子、木柜和炉灶。每种物体按名称排序并合并计数。物体数量与编号图中的实例编号相互独立。每次比较依然只标记两件候选物体。

清单用 HDF5 的 `object_names` 和同一轨迹保存的 BDDL `:objects` 核对实例，固定设施来自 `:fixtures`。若旧记录没有 BDDL，清单只使用已记录的物体名。仅有复核 HTML 时，读取仓库内对应的 LIBERO-CF 任务文件，检查它是否包含复核页里的全部候选物体。程序不通过区域名猜测物体，不发送 BDDL 原文、目标条件、原始实例编号或采集指令身份。在 `preview.html` 和 `plan.json` 的 `jobs[].inventory` 可查看清单。Scorer 不读取它。

- `--mark-candidates` 读取 HDF5 每条轨迹 `model_file` 中的固定 `agentview` 相机和窗口起点的 `object_names`、`label_evidence/object_positions`。有碰撞盒时，结合 `object_quaternions_wxyz` 将物体局部包围盒中心转换到世界坐标，减小黑碗等物体原点偏低的影响。无盒时使用物体原点。
- 程序按采集脚本的图像翻转与方形缩放方式，将两个点投影到第 0 步的主视角副本上。正常顺序为 **1 对应 A，2 对应 B**。编号依据随机打乱后的候选顺序分配。换序核验沿用同一张图，改为 **2 对应 A，1 对应 B**。原始主视角、腕部图和 Scorer 训练输入保持不变。
- 画面外、相机后方或投影点太近的比较会跳过，原因写入 `plan.json` 的 `skipped_references`。缺少相机、物体或位姿等必要数据时会明确报错。投影不能判断遮挡。建议先检查两个瓶子、盒上黑碗和多个同类碗的引线端点。遮挡使物体身份无法确认时，标注规则要求返回 `unknown`。
- 旧的复核 HTML 仅含相对位置，无法可靠重建绝对投影。`--review-html` 仅适用于不带编号的对照实验，与 `--mark-candidates` 互斥。省略两者时直接从 HDF5 生成不带编号的计划。

| 试验 | 训练窗口 | V2 已标注 / 跳过 | 运动请求 | 仅起始帧对照 |
|---|---:|---:|---:|---:|
| Object 04 | 25 | 13 / 12 | 25 | 25 |
| OOD 05 | 25 | 11 / 14 | 25 | 25 |
| Spatial 03 | 25 | 13 / 12 | 25 | 25 |
| Spatial 10 | 25 | 13 / 12 | 25 | 25 |

上表是原 V2 数据在投影检查前的抽样情况。实际请求数以 plan 输出为准。打开每个工作目录的 `preview.html`，核对两条指令、目标身份和时间顺序。先用自己的判断记录 A、B、tie 或 unknown，再看 VLM 的投票。不要用最终抓起哪个物体作为所有窗口的人工真值。

- 默认 `--splits train`、`--limit-per-task 25`。抽查时按划分、实际对象和 V2 保留情况轮换，优先选择距首次闭爪 11–30 步的窗口。抽查样本不代表总体分布。
- 主判断看到相对时刻 0 和 +5 的主视角与腕部画面。只有相邻窗口也合格时才补充 −5、+10 上下文。要求动作和上下文均在首次闭爪之前，避免直接看到抓取结果。
- `--start-control` 每个比较增加一次仅看 0 时刻双视角及同一编号图的诊断，不影响训练标签。省略可减少调用。
- `--reverse-check` 每个比较增加一次多帧请求，交换 A 和 B 顺序，必须两次选择同一物体才接受。两个选项可叠加。
- 若某场景有 K 类训练行为，每窗会比较实际抓起对象与另外 K−1 个对象。总判断次数为比较次数乘以启用的模式数。以 plan 的输出为准。三个试验目录各自独立。

## 2. 用自己的 VLM 服务标注

使用支持多图内联 JPEG、Bearer 认证和 Chat Completions 消息结构的服务。启用编号后，每个运动请求含 5–9 张图，首帧对照含 3 张。编号图不额外增加请求次数，会增加图像输入量。每次独立发送标注规则、A/B 两条候选指令、编号映射及带相对时间和视角的图像，无需提供聊天记录、采集指令身份或最终抓取结果。

下面使用 [OpenAI GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra)。脚本为该模型使用 developer 消息和[结构化输出](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat)，省略 temperature 参数。若使用其他兼容模型，替换完整的 HTTPS 路径和模型标识，服务需接受 temperature=0 并返回 choices[0].message.content 文本。也支持回环地址上的本地 HTTP 服务。请只将 OpenAI 密钥用于官方地址。

```bash
export VLM_ENDPOINT='https://api.openai.com/v1/chat/completions'
export VLM_MODEL='gpt-6.3-astra'
read -rsp 'VLM API key ' VLM_API_KEY
echo
export VLM_API_KEY

SUITE=object
WORK="$PILOT/$SUITE"

python eval/build_vlm_preferences.py label \
  --work-dir "$WORK" --max-requests 2
```

先检查第一个窗口的多帧与首帧结果。终端打印选择，`$WORK/votes/` 下有每次的 JSON 选择和简短理由。服务应返回这样的 JSON。

```json
{"choice":"A","reason":"The gripper shifts toward the first bottle while moving away from the other one."}
```

只接受 `A`、`B`、`tie`、`unknown`。拒答、格式错误或请求失败会停止并保留已完成的投票，不把调用失败算作弃权。重新运行同一命令会校验计划、模型、端点和请求内容并跳过已完成的投票。不要对同一工作目录同时运行多个 label 进程。

```bash
python eval/build_vlm_preferences.py label --work-dir "$WORK"
```

不传 `--max-requests` 会继续到所有计划完成，临时错误最多重试两次。传入正整数时会限制**本次新增请求**并关闭自动重试。服务可能对超时请求收费。更换有效投票所用模型或端点需用新的工作目录。完成所有套件标注后可执行 `unset VLM_API_KEY`。

## 3. 本地构建偏好对

```bash
python eval/build_vlm_preferences.py build \
  --work-dir "$WORK" \
  --output-dir "$PILOT/${SUITE}_preferences"
```

将 `SUITE` 改成 `ood`、`spatial` 后，重新设置 `WORK="$PILOT/$SUITE"` 并执行对应的 label 和 build。若移动了计划目录，可为 build 指定 `--preferences-dir "$V2/$SUITE"`，原索引内容须匹配。

- `$WORK/review.html` 先显示画面，展开后可核查各次投票、理由、V2 状态、稳定抓取对象和窗口 ID。
- 新偏好目录含 `manifest.json`、`episodes.jsonl`、`windows.jsonl`、`matches.jsonl`、`pairs.jsonl`、`report.json` 和 `vlm_votes.jsonl`。前五个文件保持现有 Scorer 的索引格式。原始 V2 文件不变。
- `report.json` 的 `by_task_split` 分任务统计各模式的选择、与最终抓取对象一致的次数、接收来源和冲突。与抓取结果一致仅供诊断，不能当作窗口标注准确率。对照检查主判断和起始图像在人工抽查中的正确率、弃权率及冲突案例。
- 默认只有 `instruction_swap`。可在 build 加 `--max-cross-negatives 2` 另建一个输出目录，无需重新调用 API。跨轨迹仅使用同一变体、同一划分、不同轨迹、同一首次闭爪前 10 步区段且两侧对同一对候选有反向证据的窗口。两边各用自身观测和动作。

### 具体标注规则

1. 只从 V2 训练划分中合格的实际抓取轨迹统计候选物体，沿用原索引的每类最少训练轨迹数和场景指令目录。统计发生在几何窗口过滤之前，因此可以重新检查整类被跳过的盒上黑碗。未在训练中覆盖的物体不作为固定负例。
2. 同时选取 V2 已标注和三类几何拒绝窗口，即 `ambiguous_motion`、`local_target_not_confirmed`、`insufficient_target_progress`。保留多物体抓取、接触、重试边界、静止、已识别的共同运动等排除条件。
3. 根据种子打乱 A/B 顺序。每条请求独立发送，不指出哪条是采集指令，不提供最终抓取事件、任务编号、物体 ID、仿真几何量或 V2 结论。候选中可能有一条与原采集指令文字相同。
4. `tie` 表示两侧无明显优势或都不匹配，`unknown` 表示证据不足。两者都跳过。选择与实际稳定抓取物体冲突时记为 `pick_conflict`，不强行反标。启用顺序核验时，反向投票不一致记为 `order_disagreement`。只有通过校验的比较才构成偏好。
5. 若某窗只有 A 胜 B 的证据，绝不推导 A 胜 C。多个比较可以分别接受或跳过。通过校验的标签使用相同训练权重 1，最终配对仍检验每类的训练轨迹覆盖。因此接收数可能大于真正入对数。

## 4. 抽查合格后再构建训练集

100 窗计划仅抽训练划分，不能直接用于早停。正式构建需要包含验证划分，保留原始初态划分并使用新的工作目录。以下以 Object 04 为例，设 0 取消窗口数上限。**先看请求数量和开销，再执行 label**。重新生成的计划不会自动复用其他工作目录的付费投票。

```bash
WORK="$ROOT/vlm_scene_full_v1/object04"
PREF="$ROOT/vlm_scene_full_v1/object04_preferences"

python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/object" --tasks 4 \
  --splits train validation --limit-per-task 0 --mark-candidates \
  --work-dir "$WORK"

python eval/build_vlm_preferences.py label --work-dir "$WORK"

python eval/build_vlm_preferences.py build \
  --work-dir "$WORK" --output-dir "$PREF"
```

检查 `report.json` 的 `pairing.split_counts` 和 `warnings`。训练与验证均需存在偏好对。若某类在验证初态中从未出现，VLM 不会凭空增加实际行为。调整配对方法时，应在固定的独立评估样本上比较，避免把更换验证标签造成的变化误判为模型提升。

然后在 OpenPI 环境中复用现有训练入口。新索引需要新的特征缓存。以下示例在同一个 Bash 会话中继续执行，保留上面的 ROOT 和 PREF。

```bash
deactivate
source openpi-cf/.venv/bin/activate
export PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_triton_gemm=false"

PI="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
FEAT="$ROOT/vlm_scene_full_v1/object04_pi05.hdf5"
RUN=outputs/pick_scorer/vlm_scene_v1/object04_no_state

python -u -m pick_scorer.export_features \
  --preferences-dir "$PREF" --checkpoint-dir "$PI" \
  --config-name pi05_libero --splits train validation --output "$FEAT"

python -u -m pick_scorer.train \
  --preferences-dir "$PREF" --features "$FEAT" --output-dir "$RUN" \
  --state-mode none --action-mode full --seed 7
```

验证与屏蔽动作对照沿用 [Scorer 指南](../pick_scorer/README.md)。
