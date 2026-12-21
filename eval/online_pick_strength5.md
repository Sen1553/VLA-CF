# 在 LIBERO-CF 中测试强度 5

本页默认在稳定抬升后停用引导。测试首次闭爪时停用请使用[实验一命令](online_pick_first_close.md)。

继续使用第 12 轮 Full Scorer，无需重新训练或采集。相对强度 0.5，唯一改变的引导参数是 `--strength 5`。它将速度修正系数放大十倍，可能导致抓空或动作失稳。用相同的 20–24 号初态、种子 7 和相同的重规划规则做对照。仅用于仿真诊断。

## 同步一次

用 Git 同步后可跳过解压。使用压缩包时，先把文件放到 Ubuntu 家目录，解压会替换同名评估代码和说明文件。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
unzip -o "$HOME/online_pick_names_v2.zip"
```

## 终端 A

用 Ctrl+C 停掉之前监听 8001 的服务，再启动。同样的引导设置下，后续只需要改这一处 `--strength` 并重启服务。首次请求需要等待编译。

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

## 终端 B

不用传旧的 `--args.model_name xy050_probe`。在线评估按服务实际参数自动分组，不会将新结果写入旧目录。

```bash
cd ~/data/new_python_project/CRL_Project/VLA-CF
LAB="$PWD/libero-cf-3820/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

run_pick_probe() {
  nice -n 10 "$LAB" -u -m eval.main_cf \
    --args.host 127.0.0.1 --args.port 8001 \
    --args.task_suite_name "libero_cf_$1" \
    --args.starting_task_id "$2" --args.num_tasks 1 \
    --args.init_state_start 20 --args.num_trials_per_task 5 \
    --args.guidance_arm paired --args.replan_steps 5 --args.seed 7 \
    --args.expected_modality vision_language --args.low_load
}
```

先运行一组 Object04，核对参数和视频，确认是否出现抓空、振荡或过冲。每个任务依次跑 5 条引导和 5 条基线轨迹。每条命令只运行一次。

```bash
run_pick_probe object 3
```

再分别运行 Spatial10 和 OOD01。

```bash
run_pick_probe spatial 9
run_pick_probe ood 0
```

## 汇总

```bash
"$LAB" eval/summarize_online_guidance.py rollouts/pi05/xy_unit_s5_t0.5_n10_k5_seed7_pick
```

在 `Settings` 核对 `guidance_strength` 为 5，检查 `Pick`、`Place`、`NoPick` 和 `XY_median`。对比 0.5 时单独汇总旧目录，避免混合不同配置。

```bash
"$LAB" eval/summarize_online_guidance.py rollouts/xy050_probe
```

- 目录示例为 `rollouts/pi05/xy_unit_s5_t0.5_n10_k5_seed7_pick/object04-guided-i020-024-时间戳/`。
- 文件名示例为 `rollout_object04_guided_xy_unit_s5_t0.5_n10_k5_seed7_pick_020_deviation_only.mp4`。基线实际关闭引导，用 `baseline_xy_unit_s0_vs5` 标记这组对照。
- MP4、JSON、PLY 共享文件名主干，初态序号在结果标签前。完整指令保存在轨迹中。两个组的目录必须一起保留，便于[配对分析](online_pick_guidance.md)。
