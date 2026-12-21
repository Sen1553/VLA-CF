# π0.5 在线抓取引导与配对验证

先在 Spatial10（任务 ID 9）上跑初态 20、21。每个初态分别执行一次引导和一次基线，共四条完整轨迹。此次只检查流程与停引导时机。两组串行运行，复用一个 π0.5 服务、一份 Full 权重。可以直接使用第 12 轮 `full/best.npz`，无需重新采集、标注、导出特征或训练。

## 同步代码

在 sen1553 的 Ubuntu 仓库中运行。若已通过 Git 同步本次修改，可跳过解压。使用压缩包时先把它上传到家目录，解压会覆盖包内同名代码和说明文件。保留之前训练用的 `openpi-cf` 与权重，服务启动时会校验编码器和模型源码。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
unzip -o "$HOME/online_pick_v1.zip"
```

## 终端 A 启动服务

先退出占用同一显卡的旧模型服务。下面的强度 0.1 是在线试验起点。配对模式要求服务强度为正，基线由客户端逐次关闭引导。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
PY="$PWD/openpi-cf/.venv/bin/python"
PI="$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
export PYTHONPATH="$PWD:$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PY" -u -m pick_scorer.serve_guided \
  --checkpoint-dir "$PI" --checkpoint "$RUN/full/best.npz" \
  --axes xy --normalization unit --max-time 0.5 --strength 0.1 \
  --seed 7 --host 127.0.0.1 --port 8001
```

确认服务打印了 `direct_xy`、`guidance_normalization=unit`、`scorer_state_mode=none` 和 `guidance_stop=client_pick_complete_v1`，并开始监听。首次运行两种采样路径都可能等待 JAX 编译。

## 终端 B 运行配对验证

在新的终端执行。首次用 2 个初态。低负载模式在查询前暂停 250 毫秒并检查 Linux 内存和内核异常标志，出错即停。它无法保证主机不会再卡死。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

nice -n 10 "$LAB" -u -m eval.main_cf \
  --args.host 127.0.0.1 --args.port 8001 \
  --args.task_suite_name libero_cf_spatial \
  --args.starting_task_id 9 --args.num_tasks 1 \
  --args.init_state_start 20 --args.num_trials_per_task 2 \
  --args.guidance_arm paired --args.replan_steps 5 --args.seed 7 \
  --args.expected_modality vision_language --args.low_load
```

先跑引导组，再跑基线。两组恢复相同初态。相同场景、初态和策略查询起始步共用同一个噪声键。两组各自根据自身传感器信号决定何时重规划，触发步可能不同。基线从第一步起就走原始采样器，两个组在首次触发时都会丢弃队列中的剩余动作。这使重规划规则保持一致，与一直固定每 5 步重规划的历史基线有区别。

## 核查结果

终端最后打印 `Paired guidance report`。按上面强度 0.1 的命令，报告位于 `rollouts/pi05/xy_unit_s0.1_t0.5_n10_k5_seed7_pick/spatial10-guided-*/paired_guidance.json`，其中 `directories` 给出两组的运行目录。每个目录保留 `videos/*.mp4`、`trajectories/*.json`、`run_config.json` 和 `metrics_summary.json`。旧实验目录无需迁移。

在线评估从服务读取参数，自动生成目录名和视频、轨迹、点云的共同文件名。用 `--args.model_name` 自定义输出时仅替换 `pi05` 这一层。标签 `xy_unit_s5_t0.5_n10_k5_seed7_pick` 表示 XY、单位范数、强度 5、引导时间上限 0.5、去噪 10 次、每轮最多执行 5 步、策略种子 7 和抓取后停用。环境种子与策略种子不同时额外写入 `env`。基线文件用 `baseline_xy_unit_s0_vs5` 表示实际强度 0，对照强度 5。完整指令和模型信息保留在轨迹及运行配置中。

1. 先检查 `valid_pairs=2`、`excluded=0`。错误或初态已满足任务的轨迹不计入配对分母。查看 `episodes.guided` 中的 `guided_queries`、`stop_step`、`reference_step` 和 `post_stop_queries`。未抓起时停用步可以为空。
2. 将 `stop_minus_reference_steps` 和视频对照。负值表示传感器判定早于仿真参考。所有步号从首次策略动作的 0 开始，排除等待步。轨迹文件 `pick_guidance.queries` 中，触发后的每次请求都应为 `guidance_enabled=false`。若仿真参考和传感器只有一方触发，检查 `stop_without_reference` 和 `reference_without_stop`。
3. 主要比较 `correct_first_pick_rate`，同时看 `wrong`、`no_pick`、`ambiguous`、`wrong_to_correct`、`correct_to_wrong` 和最终按指令放置的 `following_success_rate`。分母为两组均有效的配对数，包含没有抓起的轨迹。抓错后也停止引导，不使用指定目标身份决定何时停用。

确认流程正常后，固定配置继续分批跑其他初态。Spatial10 共有 50 个初态，可先用 20–24 做调试，再将 25–49 留给固定配置的评测。不要重复计入已用于调参的初态。该任务已参与离线分析，汇报跨任务泛化时还应使用未参与选参的任务。

## 控制逻辑

- 每次只传当前任务的一条指令。π0.5 生成 10 步动作，每次最多执行前 5 步。每次查询的 10 次去噪中，第 6–10 次基于干净动作估计求梯度。直接修正仅作用于前 5 步的 XY。将 10 个分量的梯度映射到策略坐标后整体做一次单位 L2 归一化，范数不超过 `1e-8` 时不修正。强度乘在速度修正上，实际积分还包含步长。
- 在线判定只读已执行的闭合指令、两指关节开度和末端高度。连续 5 步闭合、每步开度 3–75 mm、开度极差 ≤2 mm、每步末端均比本次闭合最低点抬高 ≥30 mm 时触发。未确认时重新张开会重置本次尝试。首次确认后直到本回合结束都保持关闭，掉落也不重启。下一回合自动重置。
- 物体位置、接触和物体跟随只供独立的首次抓取评估。它复用采集端的 `StablePickDetector`，有误判可能。原有任务成功判定照常结束回合。此流程使用 `eval.main_cf`，原有 `collect_pick_data.py` 仍用于仅采集抓取片段。
