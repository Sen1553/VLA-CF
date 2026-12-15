# π0.5 在 LIBERO-CF 三个套件上的抓取采集

在 sen1553 的 Ubuntu Bash 中分步执行。从仓库根目录运行，先将新版 `eval/` 文件同步到这台机器。使用原始 π0.5 的视觉和语言输入，关闭 Scorer 引导。整个流程不训练模型。

首轮选择 9 个任务，每个任务用初态 0–19，每个初态独立运行两次，计划每套件 120 条，共 360 条。Object04 作为原有实验的对照。任务序号从 01 开始，命令中的 ID 从 0 开始。

| 套件 | 任务和指令目标 | 采集 ID | 历史指定物体 / 其他物体放置成功次数 |
|---|---|---|---|
| Object | 01 奶油奶酪、04 沙拉酱、09 字母汤 | 0 3 8 | 4/33、11/34、8/41 |
| OOD | 01 可乐罐、05 杯子、13 香蕉 | 0 4 12 | 7/43、8/41、15/21 |
| Spatial | 03 饼干盒、10 烤盅旁的黑碗、13 木柜上的黑碗 | 2 9 12 | 21/26、7/39、41/8 |

选题依据为 `rollouts/whole_experiment/pi05/` 下三个 `vision_language` 实验的 `metrics_summary.json`。每个任务历史上运行了 50 次，上表记录同一目的地的放置结果，未列出超时等未完成轨迹。新采集直接记录首次稳定抓取。这里是探索性子集，后续若训练使用了这些任务，另留未参与开发的任务或初态用于独立评测。

## 1. 终端 A 启动策略

如果已有普通 π0.5 LIBERO 服务运行在 8000 端口，可直接到第 2 步。下面假设 openpi 环境位于 `openpi-cf/.venv`。如果你已经激活平时运行 π0.5 的环境，跳过 `source`。虽然启动入口文件名含 Object04，`policy` 子命令只启动通用的 `pi05_libero` 服务。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source openpi-cf/.venv/bin/activate
bash pick_scorer/object04_no_state.sh policy
```

默认读取 `$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero`。保持该终端运行。不要连接带有引导的 8001 服务。

## 2. 终端 B 准备采集环境

沿用之前采集 Object04 的 LIBERO 配置和渲染设置。设置 Bash 数组只保存公共参数，不会启动采集。若不需要单独的 MP4，删掉 `--args.save_video`。HDF5 内仍有两路画面。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
source libero-cf-3820/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
DATA=datasets/libero_cf_pick/multi_pick_01
mkdir -p "$DATA"
PICK=(python eval/collect_pick_data.py
  --args.host 127.0.0.1 --args.port 8000
  --args.expected_modality vision_language
  --args.num_init_states 20 --args.repeats_per_init 2
  --args.seed 7 --args.replan_steps 5
  --args.finish_query_after_pick --args.save_video --args.stop_on_error)
```

重新开终端时要重新运行第 2 步。已有文件不会被覆盖。若想开始全新一轮，换一个新的 `DATA` 目录。

## 3. 在终端 B 依次采集

先运行 Object。每条轨迹记录至首次稳定抓起，尽可能执行完当前 5 步查询。文件内同时保存三项任务的轨迹，任务由 `task_id` 和 `task_key` 区分。

```bash
"${PICK[@]}" --args.task_suite_name libero_cf_object \
  --args.task_ids 0 3 8 --args.max_steps 280 \
  --args.output_path "$DATA/object.hdf5"
```

然后运行 OOD。

```bash
"${PICK[@]}" --args.task_suite_name libero_cf_ood \
  --args.task_ids 0 4 12 --args.max_steps 220 \
  --args.output_path "$DATA/ood.hdf5"
```

最后运行 Spatial。

```bash
"${PICK[@]}" --args.task_suite_name libero_cf_spatial \
  --args.task_ids 2 9 12 --args.max_steps 220 \
  --args.output_path "$DATA/spatial.hdf5"
```

## 4. 检查三个 HDF5 文件

确认每个文件显示 `run_status: complete`、`model_name: pi05`、`input_modality: vision_language` 和 120 条轨迹。若实际数量不足，先检查中断或运行错误。

```bash
for suite in object ood spatial; do
  python eval/inspect_pick_data.py --args.hdf5_path "$DATA/$suite.hdf5" --args.list_limit 1
done
```

## 5. 单独为每个套件构建 V2 偏好索引

可直接从原始 HDF5 构造，不需要另跑 `pick_action_windows.py`。这三个偏好目录先用于诊断。检查 `report.json` 的 `supervision` 和 `pairing.split_counts`。如果某个场景只有一种实际抓取行为，先记录结果，勿将缺少偏好对解读为标注失败。

```bash
for suite in object ood spatial; do
  python eval/build_pick_preferences.py \
    --args.hdf5_path "$DATA/$suite.hdf5" --args.directional.version v2 \
    --args.output_dir "$DATA/${suite}_v2" || break
done
```

## 6. 按任务查看抓取表现和标注覆盖率

下方命令只读已采集数据。`pick` 是成功抓起任意物体的比例，`correct` 是成功抓起指令目标的比例，分母均为正常完成的有效尝试，包含未抓起物体的超时。运行异常和无效初态单独计入 `excluded`。`correct_given_pick` 只在已成功抓起的轨迹中计算抓对率。`labeled` 是候选动作窗口中的标注占比，末尾字典为实际抓起物体的次数。

```bash
python - "$DATA" <<'PY'
from collections import Counter, defaultdict
import json, sys
from pathlib import Path
import h5py

root = Path(sys.argv[1])
def rate(n, d):
    return f"{n}/{d} ({n/d:.1%})" if d else "n/a"
for suite in ("object", "ood", "spatial"):
    tasks = defaultdict(Counter)
    objects = defaultdict(Counter)
    lookup = {}
    with h5py.File(root / (suite + ".hdf5"), "r") as f:
        print(suite, f.attrs["run_status"], f.attrs["model_name"], f.attrs["input_modality"])
        for name, g in f["data"].items():
            a = g.attrs
            task = int(a["task_id"]) + 1
            lookup[name] = task
            c = tasks[task]
            c["total"] += 1
            if a["status"] != "complete" or a["end_reason"] == "invalid_initial":
                c["excluded"] += 1
                continue
            c["attempts"] += 1
            if a["pick_valid"]:
                c["picks"] += 1
                c["match"] += int(a["pick_matches_prompt"] == 1)
                objects[task][a["actual_picked_object_id"]] += 1
    with (root / (suite + "_v2") / "windows.jsonl").open(encoding="utf-8") as source:
        for line in source:
            w = json.loads(line)
            c = tasks[lookup[w["trajectory_id"]]]
            c["candidates"] += 1
            if w["label_status"] == "auto_labeled":
                c["weak" if w["label_confidence"] == "approach_trend" else "strong"] += 1
    for task, c in sorted(tasks.items()):
        print(f"  {task:02d} rollout={c['total']} excluded={c['excluded']}",
              "pick=" + rate(c["picks"], c["attempts"]),
              "correct=" + rate(c["match"], c["attempts"]),
              "correct_given_pick=" + rate(c["match"], c["picks"]),
              "labeled=" + rate(c["strong"] + c["weak"], c["candidates"]),
              f"strong={c['strong']} weak={c['weak']}", dict(objects[task]))
PY
```

## 7. 可视化抽查

以下命令会生成三个离线 HTML，可复制到 Windows 打开。文件较大时可追加 `--endpoints-only` 仅显示首尾画面。优先按任务和实际抓取物体筛选，检查距首次闭爪 11–30 步的窗口。实色为强监督，斜纹为弱监督，灰色为跳过。覆盖率上升并不能单独证明标签可靠。

```bash
for suite in object ood spatial; do
  python eval/visualize_pick_windows.py --preferences-dir "$DATA/${suite}_v2" || break
done
```

首轮重点对比每个任务的抓对率、抓错对象分布和强弱窗口覆盖。仅凭一次小样本采集无法判断 Scorer 是否改善了指令遵循。
