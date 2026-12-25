# 用几何规则和 VLM 分阶段标注抓取偏好

从 V2 的 `windows.jsonl` 读取完整执行的 5 步窗口。默认 `--routing hybrid` 使用混合标注 v3。每条轨迹默认最多送审一次早期关键比较和一次中后期疑难比较。方案 A 在 plan 阶段加入 `--early-limit 2`，早期最多两次，中段和近物段仍合计最多一次。Scorer 仍然只用起始双视角、评价指令和这一窗的 5 步实际动作。使用 `--state-mode none` 训练时不输入本体状态。

整个流程分为 `plan`、`label`、`build` 三步。**只有 label 会将场景物体清单、两条候选指令、相对帧序号、双视角 JPEG 和启用的物体编号参考图发送至你配置的服务，可能计费。** 先核查预览和请求数。不要把 API 密钥写进代码、计划文件、终端历史或聊天。

## 分工和边界

用首次稳定抓起的物体作为候选 i，每个有唯一指令的其他合法实例分别作为 j。比例 r 等于窗口起点末端到 i 的三维距离，除以该轨迹初始时末端到 i 的距离。HDF5 使用第 0 帧，复核页使用最早的完整窗口起点。按空间进度逐窗判断，若机械臂退回，可能重新进入前段。95%、80% 和 60% 是三个套件共用的实验设定，尚未用人工标签校准。

将两物体位置固定在窗口起点。令末端五步净位移为 Δ，物体 k 的方向余弦为 cosₖ，接近量 gₖ 为起点距离减终点距离。沿用源 V2 的 `margin_m`（默认 2 mm）。同时满足以下三项即可通过规则。

- 目标接近量 gᵢ ≥ 2 mm。
- 方向优势 ‖Δ‖ × (cosᵢ − cosⱼ) ≥ 2 mm。
- 相对接近量 gᵢ − gⱼ ≥ 2 mm。

| 阶段 | 主要判断依据 | VLM 的作用 |
|---|---|---|
| 起步段 r ≥ 95% | 只接收方向明确的比较 | 跳过共同运动和不明确的起步 |
| 早期 80% ≤ r < 95% | VLM 决定优先复核的比较，其他明确比较由规则处理 | 每条轨迹默认最多一次，方案 A 最多两次，覆盖规则模糊、判断冲突、距离相近或最近距离排错的关键比较 |
| 中段 60% < r < 80% | 规则优先 | 中段和近物段合计最多一次，仅复核模糊或冲突的比较 |
| 近物段 r ≤ 60% | 规则优先 | 与中段共享复核机会 |

对三维证据不明确的窗口，也检查交换 i 和 j 后是否符合规则。另将位移和物体方向投影到水平 XY 平面，使用相同判据检查运动方向。发生以下情况时，依次优先复核。

1. 三维判断更支持 j、水平判断更支持 i。反向冲突且两者起始距离差不超过 20 mm 时也复核。水平判据可以发现下降过程中被高度差掩盖的对齐动作。
2. 三维判断对两侧均无明确优势，且位移和物体方向可用。
3. 仅早期，规则支持 i 但起始时 j 更近，或 i 只近了 20 mm 以内。

同优先级先选择起始距离差绝对值较小的比较，再选较早的查询。未入选的模糊或冲突比较跳过，已明确通过规则的普通早期比较可以保留。送审后只使用该次 VLM 判断，平局、看不清、换序不一致或与最终抓取冲突均不接收，不回退到原规则。每个判断只覆盖自己的窗口和对手。若 VLM 接受但三维运动不支持，训练采样仍降权。

只使用结束早于首次闭爪的无接触窗口。多目标抓取、共同前缀、明显静止、未确认重试等仍按原规则排除。几何判断只看这五步，V2 的弱标注不会自动转成强标签。一个窗口可以对 j 由规则通过、对另一候选由 VLM 判断。未通过的比较不会根据其他比较或最终抓取补标。旧计划按原版本处理。若要做全 VLM 对照，在新目录执行 `plan --routing vlm`。

## CF19 方案 A

已有 19 个任务的 `windows_v2` 时，在采集环境的仓库根目录执行以下命令。旧的 `hybrid_v3` 保持原样。规划时按原优先级选择前两项合格的早期比较，同一窗口对两个不同候选的比较各占一个名额。编号图无效时顺延。预算中的 `vlm_windows` 是送审的不同窗口数，`requests` 是包含启用的对照在内的请求数，不含失败重试。

```bash
export RAW="$PWD/datasets/libero_cf_pick/cf19_v1"
export V2="$RAW/windows_v2"
export H="$RAW/hybrid_v3_e2_l1"
export PREF="$H/combined_limited"

for s in object spatial ood; do
  python -u eval/build_vlm_preferences.py plan \
    --preferences-dir "$V2/$s" --work-dir "$H/$s" \
    --routing hybrid --early-limit 2 --splits train validation \
    --limit-per-task 0 --mark-candidates --seed 7 || break
done
```

逐套件核对请求数和预览。已完成 plan 的套件无需重跑。后续 label 和 build 从计划读取额度，继续使用同一个 H。在配置服务和密钥后执行 label，中断后重新执行该循环会复用相同计划、模型、服务下已校验的投票。

```bash
for s in object spatial ood; do
  python -u eval/build_vlm_preferences.py label --work-dir "$H/$s" || break
done
```

三套投票完成后再分别 build。合并时沿用 19 个任务的内部训练和验证划分。在线调参和正式测试任务留在离线标注范围外。

```bash
for s in object spatial ood; do
  python eval/build_vlm_preferences.py build --work-dir "$H/$s" \
    --max-cross-negatives 2 --output-dir "$H/${s}_preferences" || break
done

python -m pick_scorer.holdout \
  --preferences-dirs "$H/object_preferences" "$H/spatial_preferences" "$H/ood_preferences" \
  --limit-one-sided-swaps --output-dir "$PREF"
```

## 旧计划兼容与离线重放

打算使用 v3 时直接进入第 1 节，在新目录执行 plan。v3 会选择以前未投票的窗口，不能仅凭旧票得到完整结果。保留旧版 plan 可以继续原有的 label 和 build。新建对照计划可用 `--routing hybrid-v2`。

已完成 `hybrid_pick_plan_v1` 的用户可在仓库根目录直接离线重放。无需密钥、仿真环境和 π0.5。以下示例复用每个任务 10 窗的三个旧计划。为输出选择没有使用过的目录。

```bash
ROOT=datasets/libero_cf_pick
OLD="$ROOT/hybrid_trial_10"
NEW="$ROOT/hybrid_trial_10_v2"
for SUITE in object ood spatial
do
  python eval/build_vlm_preferences.py build \
    --work-dir "$OLD/$SUITE" --replay-routing \
    --output-dir "$NEW/${SUITE}_preferences" || break
done
```

三次 build 均成功后，合并查看 `report.json` 的 `priority_sampling.by_type`。

```bash
python -m pick_scorer.holdout \
  --preferences-dirs "$NEW/object_preferences" "$NEW/ood_preferences" "$NEW/spatial_preferences" \
  --output-dir "$NEW/combined"
```

重放先校验原计划、源索引、投票和请求签名，仅复用已验证的判断。在旧工作目录生成单独的 `review_v2.html`，新报告中的 `budget.requests` 是采用 v2 分工时的理论请求数，实际新增量见 `replay.new_requests`。仅含 train 的试验数据只能用于审计。新版计划直接 build，无需重放。

## 1. 本地准备试验

在 Ubuntu 仓库根目录用采集环境执行。依赖 `numpy`、`h5py`、`Pillow` 和 Python 3.8+，无需启动 π0.5、仿真器或安装某家服务的 SDK。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source libero-cf-3820/bin/activate

ROOT=datasets/libero_cf_pick
V2="$ROOT/window_review_v2"
PILOT="$ROOT/hybrid_v3"
```

Object、Spatial、OOD 共用同一套命令。现有 9 个任务可以复用采集的 HDF5 和 `window_review_v2` 索引。旧计划可以直接重新 build，但只包含当时已投过票的比较。要扩大候选范围请在新目录执行 plan，新计划不会自动复用旧版投票。若后续处理 OOD 02、03、08、15，先用新版 [V2 脚本](build_pick_preferences.md)从原 HDF5 重建这些任务的旧索引，以解析被替换的参照物。

以下每项任务最多抽 25 个窗口，三个划分合计使用这个上限。仅抽查流程时可改成 2，并将 PILOT 换成独立目录。先看计划规模再决定是否调用服务。

```bash
python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/object" --splits train validation test --limit-per-task 25 \
  --work-dir "$PILOT/object" --mark-candidates

python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/ood" --splits train validation test --limit-per-task 25 \
  --work-dir "$PILOT/ood" --mark-candidates

python eval/build_vlm_preferences.py plan \
  --preferences-dir "$V2/spatial" --splits train validation test --limit-per-task 25 \
  --work-dir "$PILOT/spatial" --mark-candidates
```

`--tasks` 使用从 1 开始的 BDDL 任务编号，例如 Object 04 填 4。省略时处理该目录中符合条件的所有任务。打开 `$PILOT/object/preview.html` 核对阶段、几何证据、编号和指令。跨机器查看时一同复制同级 `frames/` 目录。终端与 `plan.json` 的 `budget.requests` 给出待投票总次数，包含对照，不含重试。若为 0，跳过密钥设置和 label，直接 build。

### 场景清单和编号图

每次独立请求的第一段用户内容是场景物体及固定设施的名称和数量，随后是 A、B 指令、可选的编号图和原始双视角画面。清单自动生成，不增加请求次数，增加少量输入文本。多帧、首帧对照和 A/B 换序共用同一份清单。清单只提供识别线索，物体可能被遮挡或位于画面外。

例如 OOD 05 的清单包含 2 个黑碗、1 个饼干盒、1 个杯子和 1 个盘子，固定设施包括桌子、木柜和炉灶。每种物体按名称排序并合并计数。物体数量与编号图中的实例编号相互独立。每次比较依然只标记两件候选物体。

清单用 HDF5 的 `object_names` 和同一轨迹保存的 BDDL `:objects` 核对实例，固定设施来自 `:fixtures`。若旧记录没有 BDDL，清单只使用已记录的物体名。仅有复核 HTML 时，读取仓库内对应的 LIBERO-CF 任务文件，检查它是否包含复核页里的全部候选物体。程序不通过区域名猜测物体，不发送 BDDL 原文、目标条件、原始实例编号或采集指令身份。在 `preview.html` 和 `plan.json` 的 `jobs[].inventory` 可查看清单。Scorer 不读取它。

- `--mark-candidates` 读取 HDF5 每条轨迹 `model_file` 中的固定 `agentview` 相机和窗口起点的 `object_names`、`label_evidence/object_positions`。有碰撞盒时，结合 `object_quaternions_wxyz` 将物体局部包围盒中心转换到世界坐标，减小黑碗等物体原点偏低的影响。无盒时使用物体原点。
- 程序按采集脚本的图像翻转与方形缩放方式，将两个点投影到第 0 步的主视角副本上。正常顺序为 **1 对应 A，2 对应 B**。编号依据随机打乱后的候选顺序分配。换序核验沿用同一张图，改为 **2 对应 A，1 对应 B**。原始主视角、腕部图和 Scorer 训练输入保持不变。
- 仅送 VLM 的比较需要编号图。画面外、相机后方或投影点太近的比较会跳过，原因写入 `plan.json` 的 `skipped_references`。缺少相机、物体或位姿等必要数据时会明确报错。投影不能判断遮挡。建议先检查两个瓶子、盒上黑碗和多个同类碗的引线端点。遮挡使物体身份无法确认时，标注规则要求返回 `unknown`。
- 旧的复核 HTML 仅含相对位置，无法可靠重建绝对投影。`--review-html` 仅适用于不带编号的对照实验，与 `--mark-candidates` 互斥。省略两者时直接从 HDF5 生成不带编号的计划。

| 九任务全量，投影检查前 | 比较 | 规则通过 | 送 VLM | 跳过 | 含起始帧对照的请求 |
|---|---:|---:|---:|---:|---:|
| train | 7,730 | 6,362 | 302 | 1,066 | 604 |
| validation | 1,029 | 843 | 44 | 142 | 88 |
| test | 2,290 | 1,857 | 97 | 336 | 194 |
| 合计 | 11,049 | 9,062 | 443 | 1,544 | 886 |

上表使用 `window_review_v2` 的复核页、全部 2,949 个候选窗口和 `--limit-per-task 0` 估算。上面的 25 窗命令只抽取一部分，实际请求数以 plan 输出为准。`budget.all_vlm_requests` 是将计划内全部比较都发给 VLM 的理论值。打开每个工作目录的 `preview.html`，核对两条指令、目标身份和时间顺序。先用自己的判断记录 A、B、tie 或 unknown，再看 VLM 的投票。不要用最终抓起哪个物体作为所有窗口的人工真值。

- 默认 `--splits train`、`--limit-per-task 25`。v3 小试验先计算完整候选路由，再在每个任务的各划分内按早期、中段、近物送审窗口和本地窗口的数量比例分配名额。小样本存在取整误差，个别任务可能没有送审窗口。选中窗口留有 `pilot_review_window` 标记，避免全量中未被选中的疑难比较因抽样而自动升级。复核页勾选“只看交给 VLM 的比较”，可查看每次送审的起止图像和阶段证据。
- 主判断看到相对时刻 0 和 +5 的主视角与腕部画面。只有相邻窗口也合格时才补充 −5、+10 上下文。要求动作和上下文均在首次闭爪之前，避免直接看到抓取结果。
- `--start-control` 每个交给 VLM 的比较增加一次仅看 0 时刻双视角及同一编号图的诊断，不影响训练标签。省略可减少调用。该诊断仅覆盖送审的比较。
- `--reverse-check` 每个交给 VLM 的比较增加一次多帧请求，交换 A 和 B 顺序，必须两次选择同一物体才接受。两个选项可叠加。
- 若有 K 个具有唯一指令的合法实例，每窗比较该轨迹首次稳定抓起的实例与另外 K−1 个实例。即使某物体从未被抓过，也可以进入比较。请求次数为实际交给 VLM 的比较次数乘以启用的模式数，另计可能的失败重试。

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

先检查前两个判断。终端打印选择，`$WORK/votes/` 下有每次的 JSON 选择和简短理由。仅在建计划时启用 `--start-control` 才有首帧对照。服务应返回这样的 JSON。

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
- `vlm_votes.jsonl` 逐对记录 `route`（rule、vlm、skip）、`geometry` 和结果。本地判断的 `votes` 为空。窗口中的 `opponent_sources` 记录每个通过的对手来自哪种标注，兼容字段 `vlm_opponents` 含两种来源。`report.json` 中的 `budget` 统计计划量，`accepted_by` 统计最终通过量。
- `report.json` 的 `by_task_split` 分任务统计各模式的选择、与最终抓取对象一致的次数、接收来源和冲突。与抓取结果一致仅供诊断，不能当作窗口标注准确率。对照检查主判断和起始图像在人工抽查中的正确率、弃权率及冲突案例。
- 默认启用两类偏好，每窗最多与 2 个其他窗口配对。可用 `--max-cross-negatives 0` 只做换指令消融。变更这个参数只需要重新 build 到新目录。

### 具体标注规则

1. `plan.json` 的 `catalog_targets` 取当前布局的合法实例与唯一指令目录的交集。同名物体用空间关系区分，OOD 参照物根据 BDDL 初态实际占位确定。每次只比较两个明确实例。
2. 重新检查 V2 已标注以及 `ambiguous_motion`、`local_target_not_confirmed`、`insufficient_target_progress`、`undefined_object_direction` 窗口。保留多物体抓取、接触、重试边界、静止、已识别的共同运动等排除条件。
3. 根据种子打乱 A/B 顺序。每条请求独立发送，不指出哪条是采集指令，不提供最终抓取事件、任务编号、物体 ID、仿真几何量或 V2 结论。候选中可能有一条与原采集指令文字相同。
4. `tie` 表示两侧无明显优势或都不匹配，`unknown` 表示证据不足。两者都跳过。选择与实际稳定抓取物体冲突时记为 `pick_conflict`，不强行反标。启用顺序核验时，反向投票不一致记为 `order_disagreement`。只有通过校验的比较才构成偏好。
5. **Instruction Swap** 每个明确通过的比较生成一对，权重为 1。A 胜 B 与 A 胜 C 独立判断。一个窗口有多次胜出时只创建一个正 match。查看 `report.json` 中 `pairing.scenes` 各布局的 `split_counts.train.negative_only_objects`，这些物体缺少正例，不能据此判断模型会抓取它们。
6. **Cross Trajectory** 沿用源索引 `min_train_trajectories`，默认每个行为至少有 2 条提供合格窗口的训练轨迹。选择同任务、同布局、同划分、同一首次闭爪前 10 步区段的不同轨迹。只有两窗对相同候选分别支持 A 胜 B 和 B 胜 A，才同时生成指令 A 和指令 B 下的两条反向排序。两侧都使用自身的观测和动作，任一侧达到配对上限就不再加入新比较。
7. 匹配优先使用起点相似的窗口。比较两张起始图缩放到 8×8 后的 RGB 均方根差，加上两物体相对末端向量差之和除以两窗四个向量的长度之和。相同时优先同初态及相近时刻。旧计划缺少几何信息时只比较双视角。标注、几何信息和任务编号均不进入网络输入。


## 4. 合并索引、留出整任务、训练和消融

三个目录都完成 build 后按 [跨套件训练和整任务留出](../pick_scorer/holdout.md) 操作。先选定留出任务，再导出联合特征。训练前核对报告中 train、validation 和 test 的独立初态数与两类偏好对数量。仅含换指令对的任务无法评估跨轨迹排序。要增加标注规模，可在新的 PILOT 目录提高每任务窗口数，设为 0 会计划全部可用窗口。

新混合计划及 v1 重放会在 `pairs.jsonl` 的 `sampling` 中记录几何证据。换指令时，比较同一窗口到两个物体的距离。跨轨迹时，比较两个窗口各自到同一指令目标的距离。令 `start_gap_mm` 为负侧起始距离减正侧起始距离。绝对值 ≤ 20 mm 记为起点距离接近，负值表示按最近距离会排错。这两个诊断可重叠。

正侧需至少接近 2 mm，投影和接近量都领先至少 2 mm 才有强运动证据。换指令对中，VLM 也可确认两个优势都为正但未达阈值的弱证据。跨轨迹还要求双方相对各自对手的两项优势均为正。起步段仍有其他候选未区分时，保留已通过的比较并降低抽样频率。分档与抽样详见 [Scorer 说明](../pick_scorer/README.md)。以上统计只衡量数据和请求量，仍需按任务、阶段和来源抽查标签，并在留出任务上做动作消融。

Object 01 与 Spatial 13 在训练划分的首次闭爪前各只有一种可提交行为，OOD 13 的验证划分没有可提交窗口。应分别报告各任务的样本覆盖。偏好对数量包含相同窗口的复用，不能当作独立轨迹数量。
