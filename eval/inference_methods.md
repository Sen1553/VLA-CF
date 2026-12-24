# 在本地 LIBERO-CF 评测 CAG-TF 与 PSG

从 VLA-CF 根目录启动两个终端。模型端使用 `openpi-cf/.venv` 和 JAX 版 `pi05_libero`，仿真端使用 `libero-cf-3820` 与 [main_cf.py](main_cf.py)。PSG 需要根目录的 [psg](https://github.com/QZhang2111/psg) 源码，本机验证版本为 `25fd21190727953513e9fb2a269a29d8cc95b49a`。CAG-TF 直接使用 [serve_policy_TF.py](../openpi-cf/scripts/serve_policy_TF.py)，无需 VA 权重。

## 先跑一个 Object 回合

终端一启动 [WebSocket 服务](../openpi-cf/scripts/serve_policy_methods.py)。以下显存比例适用于本次验证的 24 GB GPU，按可用显存调整。可用 `--checkpoint-dir` 指定本地权重目录。

```bash
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 TF_CUDNN_DETERMINISTIC=1
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false --xla_gpu_deterministic_ops=true"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
openpi-cf/.venv/bin/python openpi-cf/scripts/serve_policy_methods.py \
  --method cag_tf --host 127.0.0.1 --port 8002 --seed 7
```

终端二在服务就绪后运行。两种方法应使用相同的渲染器，渲染差异会改变输入图像。下面使用本机已验证的 OSMesa 软件渲染，模型仍在 GPU 上运行。

```bash
export LIBERO_CONFIG_PATH="$PWD/.libero" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
libero-cf-3820/bin/python -m eval.main_cf \
  --args.host 127.0.0.1 --args.port 8002 --args.expected-method cag_tf \
  --args.task-suite-name libero_cf_object --args.seed 7 \
  --args.num-tasks 1 --args.num-trials-per-task 1 --args.low-load
```

记下日志中的 `Rollout output directory`。停止终端一的服务，把两个命令中的 `cag_tf` 都改成 `psg` 并依次重跑。客户端会检查服务端方法、模型和采样参数，避免误连其他服务。服务端的 `--seed` 控制策略噪声，客户端的 `--args.seed` 控制仿真。两次评测分别保持这两个种子相同。

| 服务端与客户端方法名 | 引导方式 | 服务端默认参数 |
| --- | --- | --- |
| `cag_tf` | 共享噪声，清零无语言分支的提示词元和掩码，混合两组最终动作 | `--guidance-scale 1.5` |
| `psg` | 直接调用原仓库的 `PsgPolicy`，在每个 Euler 步引导六个运动维度 | `--psg-a 5 --psg-b 1` |
| `psg_g` | PSG 仅保留 grounding 增强 | 固定为 5、0 |
| `psg_d` | PSG 仅保留 direct 抑制 | 固定为 0、1 |

每次预测 10 步，执行前 5 步再查询。首次闭爪和首次稳定抓取只用于统计，均不会清空动作队列或关闭引导。请勿传入 Pick Scorer 的 `--args.guidance-stop` 等参数。服务端只接收两路图像、机器人状态、原指令与采样噪声。噪声沿用 PSG 的规则，由策略种子、任务编号、初态编号和从 0 开始的查询编号共同确定。

## 任务范围与指标

仿真端从 `LIBERO_CONFIG_PATH` 的配置读取本地 BDDL、初态和 [conditions](../libero/libero/conditions)。每项任务继续使用现有的候选条件列表和 [metadata](../libero/libero/conditions/metadata)，任一候选达成即结束回合。PSG 的 `block.json` 不参与本地任务选择和判定。

| `--args.task-suite-name` | 任务数 | 每个任务的候选条件数 | 动作上限 |
| --- | ---: | ---: | ---: |
| `libero_cf_object` | 10 | 6 | 280 |
| `libero_cf_spatial` | 15 | 4 | 220 |
| `libero_cf_ood` | 15 | 4 | 220 |

可用 `--args.starting-task-id` 和 `--args.init-state-start` 从指定编号开始。去掉示例中的 `--args.num-tasks 1 --args.num-trials-per-task 1` 会跑所选套件的所有任务，每个任务 50 个初态。`--args.low-load` 在每次请求前暂停 0.25 秒，遇到回合错误会停止。

结果保存在 `rollouts/pi05/<方法及参数>/<套件>-<时间戳>/`。保留原有的 Following、Deviation、Original Training、Touch、逐条件统计、轨迹、视频和末端点云。各回合的 `trajectories/*.json` 追加 `inference_method`，步号从预热结束后的第 0 步算起。

- **Reach** 使用 PSG 三个 CF 套件的 `first_close` 规则。在首次执行正夹爪命令后的仿真帧，比较夹爪位置到场景中所有物体及固定设施几何中心的距离。最近几何体属于指令目标即命中，不设距离阈值。未闭爪记为未命中。
- **First Pick** 复用本地 [FirstPickMetric](online_pick_guidance.py) 和 [StablePickDetector](collect_pick_data.py)。根据稳定抬升、抓取接触或协同运动判断首个抓起的物体，记录 `correct`、`wrong`、`ambiguous` 或 `no_pick`。正确率只将 `correct` 计入分子。
- `metrics_summary.json` 的 `grasp.tasks`、`grasp.pooled`、`grasp.macro` 分别提供逐任务、按回合汇总、等权任务平均的 `reach_rate` 和 `correct_first_pick_rate`。两项都排除错误回合及初态已满足候选条件的回合。
- `run_config.json` 记录服务端参数及本地条件目录内容的摘要。`evaluation_catalog.json` 保存评测使用的全部任务角色与候选条件。

## 同一套件的结果对照

下面两个占位目录替换成日志给出的实际目录。默认按回合汇总，添加 `--reduction macro` 可查看等权任务平均值。

```bash
libero-cf-3820/bin/python -m eval.compare_inference_methods \
  "rollouts/pi05/cag_tf_w1.5/libero_cf_object-<CAG时间戳>" \
  "rollouts/pi05/psg_a5.0_b1.0/libero_cf_object-<PSG时间戳>"
```

对照脚本检查任务、初态、种子、权重路径、条件、有效回合与共同查询步骤的噪声。缺失轨迹或配对不一致时会报错。各方法可在不同步数结束。表中 Original 表示原训练目标成功率，Deviation Touch Sum 是各偏离物体接触率之和，可能超过 100%。
