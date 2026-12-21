# 三个 suite 的在线配对测试

在上次的 [π0.5 在线引导服务](online_pick_guidance.md) 上固定单指令、XY、单位范数、强度 0.1、去噪后半程和抓取后停止。先用初态 22–26，避开已经测试的 Spatial10 初态 20、21。每条命令串行运行同一任务的 5 个引导回合和 5 个基线回合，保留每条视频。初态 27–49 可留给参数固定后的评测。

## 准备终端 B

在 Ubuntu Bash 中执行。保持终端 A 的 8001 服务运行。开始实验无需更新已有推理或评测代码。函数只定义一次，下面每个任务可以分开运行。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_pick_pair() {
  nice -n 10 "$LAB" -u -m eval.main_cf \
    --args.host 127.0.0.1 --args.port 8001 \
    --args.task_suite_name "libero_cf_$1" \
    --args.starting_task_id "$2" --args.num_tasks 1 \
    --args.init_state_start 22 --args.num_trials_per_task 5 \
    --args.guidance_arm paired --args.replan_steps 5 --args.seed 7 \
    --args.model_name "xy010_$3" \
    --args.expected_modality vision_language --args.low_load
}
```

## 逐条执行

第一个参数选 suite，第二个是从 0 开始的任务 ID，第三个只影响输出目录。前 3 条先看三个不同的任务，下一组再补 3 个。最后 3 条单独评估原采集任务范围之外的场景。某批失败时检查输出再决定是否重试，避免重复统计相同初态。

```bash
run_pick_pair object 3 prior
run_pick_pair spatial 2 prior
run_pick_pair ood 0 prior

run_pick_pair object 8 prior
run_pick_pair spatial 9 prior
run_pick_pair ood 4 prior

run_pick_pair object 6 new
run_pick_pair spatial 11 new
run_pick_pair ood 7 new
```

| 批次 | Object | Spatial | OOD |
|---|---|---|---|
| prior 第一批 | 04 沙拉酱 | 03 饼干盒 | 01 可乐罐 |
| prior 第二批 | 09 字母汤 | 10 烤盅旁的黑碗 | 05 杯子 |
| new | 07 番茄酱 | 12 盘子旁的黑碗 | 08 啤酒 |

prior 的任务来自先前采集范围，其中 Spatial10 已从 Scorer 训练中留出，但参与了离线分析。new 的三个任务没有出现在原 9 个采集任务中，历史 π0.5 出现过较多误放。选题参考了历史表现，结果不能直接代表整个 suite。

## 汇总

将 `eval/summarize_online_guidance.py` 同步到 Ubuntu 对应目录后执行，或将完整的两组 rollout 目录同步回 Windows 后使用本地 Python。脚本仅依赖标准库。每个引导目录和配对的基线目录需保持原名、位于同一父目录。可通过 `--csv 新文件名.csv` 另存逐初态明细。

```bash
"$LAB" eval/summarize_online_guidance.py rollouts/xy010_prior/xy_unit_s0.1_t0.5_n10_k5_seed7_pick
"$LAB" eval/summarize_online_guidance.py rollouts/xy010_new/xy_unit_s0.1_t0.5_n10_k5_seed7_pick
```

- `Pick` 和 `Place` 分别表示首次抓对率和最终按指令放置成功率，均从基线指向引导。`d_pp` 是首次抓对率的百分点变化。两组均有效才计入分母，未抓起仍参与统计。
- `W>C` 和 `C>W` 只统计抓错到抓对、抓对到抓错。另看 `NoPick` 变化。任务平均和所有配对合并的结果分开报告。
- `XY_changed` 对照首个查询执行的 5 步 XY 控制量，差值的整体 L2 范数大于 1e-6 计为发生变化。分母只包含两边均完整执行 5 步的配对。`XY_median` 表示该范数的中位数，单位为控制指令单位。该诊断只检查首段，无法单独判断方向是否正确或是否提高成功率。
- 汇总只读取已完成的 `paired_guidance.json`。9 个任务各 5 对全部有效时，prior 应有 30 对、new 应有 15 对。若同一任务和初态已经跑过多次，可以显式传入选定的多个 `paired_guidance.json` 路径，避免重复累计。
