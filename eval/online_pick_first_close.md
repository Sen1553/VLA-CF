# 实验一 · 强度 5，首次闭爪时停止引导

比较首次闭爪和稳定抬升两个停止时机。沿用第 12 轮无本体状态的 Full Scorer、单指令 XY 单位梯度、后半程去噪引导、每次最多执行 5 步和随机种子 7。使用 Object04、Spatial10、OOD01 的 20–24 号初态。仅在 LIBERO-CF 仿真中运行。

## 同步

已通过 Git 同步本次修改可跳过解压。也可把 `online_pick_first_close_v1.zip` 传到 sen1553 的家目录，然后从仓库根目录执行。解压会覆盖包内对应的评估代码、测试和说明。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
unzip -o "$HOME/online_pick_first_close_v1.zip"
```

## 终端 A 启动强度 5 服务

如果 8001 端口仍运行强度 10，先在原服务终端按 Ctrl+C。相同配置的强度 5 服务可以复用。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
export PYTHONPATH="$PWD:$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false

openpi-cf/.venv/bin/python -u -m pick_scorer.serve_guided \
  --checkpoint-dir "$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero" \
  --checkpoint outputs/pick_scorer/hybrid_v3_full/full/best.npz \
  --axes xy --normalization unit --max-time 0.5 --strength 5 \
  --seed 7 --host 127.0.0.1 --port 8001
```

## 终端 B 设置客户端

下列函数每次只跑一个任务，先引导、后基线。两组各 5 条，均保存 MP4 和逐步动作。两组在执行首个 `action[6] > 0` 的动作后立即清空剩余队列，若回合仍在进行则在下一步重新查询。首个闭爪动作本身仍可能带引导。引导组从下一步到回合结束始终关闭引导，基线始终关闭引导。若从未发出闭爪命令，引导组将持续引导到回合结束。仿真器独立确认首抓对象和最终放置。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_first_close() {
  nice -n 10 "$LAB" -u -m eval.main_cf \
    --args.host 127.0.0.1 --args.port 8001 \
    --args.task_suite_name "libero_cf_$1" \
    --args.starting_task_id "$2" --args.num_tasks 1 \
    --args.init_state_start 20 --args.num_trials_per_task 5 \
    --args.guidance_arm paired --args.guidance_stop first_close \
    --args.replan_steps 5 --args.seed 7 \
    --args.expected_modality vision_language --args.low_load
}
```

## 逐项执行

先检查曾纠正过目标选择的 Spatial10。日志应包含 `strength=5` 和 `stop=client_first_close_v1`。服务原始握手中的 `client_pick_complete_v1` 是旧服务默认值，以 `run_config.json` 的 `online_settings` 和配对报告的 `settings` 为准。若初态 23 的动作与旧实验在首次闭爪前一致，预计引导组在零基第 46 步执行闭爪后丢弃 3 步，从第 47 步起关闭引导。

```bash
run_first_close spatial 9
```

确认该任务的 `valid_pairs=5` 且 `excluded=0`，再分别运行另外两个任务。

```bash
run_first_close object 3
```

```bash
run_first_close ood 0
```

## 汇总

```bash
"$LAB" eval/summarize_online_guidance.py rollouts/pi05/xy_unit_s5_t0.5_n10_k5_seed7_close
```

共 15 对轨迹。新汇总检查实际闭爪步、下一步是否重规划以及停用后是否再次开启。早停模式允许 `stop_without_reference` 大于零，发出闭爪命令并不保证稳定抓起。优先看首抓正确率、未抓起次数和按指令放置成功率。最后一行列出两组都出现连续 10 步闭爪命令的配对数，及该段前 10 步的世界坐标 Y 净位移中位数。该指标仅用于诊断抓取时的横移。

若旧版强度 5 的结果仍在 Ubuntu 原目录，可单独汇总。两种停止方式的重规划时机不同，各自使用同规则的配对基线。跨实验比较位移时应核对是否包含相同的初态。可在汇总命令后添加 `--csv 文件名.csv` 导出逐初态数值，文件名需未被使用。

```bash
"$LAB" eval/summarize_online_guidance.py rollouts/pi05/xy_unit_s5_t0.5_n10_k5_seed7_pick
```

去掉 `--args.guidance_stop first_close` 即恢复原来的稳定抬升后停用逻辑。不要将两种实验的文件混合汇总。
