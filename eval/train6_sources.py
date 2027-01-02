"""Read-only inputs for the two train6 diagnostics. No JAX or MuJoCo imports."""

from pathlib import Path

import numpy as np

from eval import cf19_online as cf, cf19_train_probe as probe
from eval.cf19_metrics import _paired
from pick_scorer.fixed_prompt_gradients import validate_checkpoints


def load_plan(train_dir):
    """Bind to the recorded training resets and heads, never re-select a development arm."""
    plan = cf.read_json(train_dir / "probe.json")
    if plan != probe.prepare(train_dir.parent):
        raise ValueError("Train6 settings, training states, task assets or checkpoint identities changed")
    return plan


def response(plan, path):
    """Load the exact XY calibration used to train both scorers."""
    paths = {k: Path(m["path"]) for k, m in plan["models"].items()}
    records = validate_checkpoints(paths)
    sha = cf.file_sha256(path)
    with np.load(path, allow_pickle=False) as z:
        matrix = z["J"]
        expected = dict(axes="xy", horizon=5, units="mm/raw_command", order="step_then_axis",
                        split="train", preferences_fingerprint=plan["fingerprint"])
        if (matrix.shape != (2, 10) or not np.all(np.isfinite(matrix))
                or any(z[k].item() != v for k, v in expected.items())):
            raise ValueError("Expected the CF19 shared 5-step XY Jacobian")
        calibration = z["plan_id"].item()
    for name, meta in records.items():
        grad = meta["training_config"]["gradient_alignment"]
        if (meta["preferences_fingerprint"] != plan["fingerprint"]
                or meta["epoch"] != plan["models"][name]["epoch"]
                or grad["model_sha256"] != sha or grad["plan_id"] != calibration
                or grad["method"] != "full" or grad["axes"] != "xy"):
            raise ValueError(f"{name} does not match the recorded XY calibration or run")
    return dict(calibration=calibration, jacobian_sha=sha, matrix=matrix.tolist())


def episodes(train_dir, plan, task, arm, n):
    """Verify the complete five-row batch even when returning a smaller prefix."""
    if task not in probe.STARTS or arm not in probe.ARMS or not 1 <= n <= probe.COUNT:
        raise ValueError("Expected a train6 task, known arm and n=1..5")
    jobs = {j["arm"]: j for j in probe.schedule(False) if j["task"] == task}
    job = jobs[arm]
    rows = cf.read_batch(train_dir, "train", plan, job, verify=True)
    probe.check_groups(plan, job, rows)
    if arm != "baseline":
        _paired(cf.read_batch(train_dir, "train", plan, jobs["baseline"]) + rows)
    return _read_trajectories(rows, n)


def load_strength_plan(root, source):
    """Bind S5 and S7 receipts to the same Train6 resets and frozen heads as S3."""
    from eval import train6_strengths as sweep

    plan = cf.read_json(root / "train6_strengths_xy_v1" / "plan.json")
    expected = dict(schema=cf.PROCEDURE, purpose="train6_strengths_xy_v1", seed=7,
                    source=cf.digest(source), preferences_dir=source["preferences_dir"],
                    models=source["models"], choices=[[s, 0] for s in sweep.STRENGTHS])
    for field in ("tasks", "groups"):
        expected[field] = {t: source[field][t] for t in sweep.oracle.TASKS}
    if source["seed"] != 7 or any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Train6 S5/S7 settings, source, heads or training groups changed")
    return plan


def strength_episodes(root, source, plan, task, arm, n):
    """Verify a recorded S5 or S7 guided arm against its original paired baseline."""
    from eval import train6_strengths as sweep

    jobs = {(j["task"], j["arm"]): j for j in sweep.schedule(sweep.STRENGTHS)}
    if (task, arm) not in jobs or not 1 <= n <= probe.COUNT:
        raise ValueError("Expected a Train6 S5/S7 guided arm and n=1..5")
    base_job = next(j for j in probe.schedule(False) if j["task"] == task and j["arm"] == "baseline")
    base = cf.read_batch(root / "train6_s3_h0_seed7", "train", source, base_job, verify=True)
    probe.check_groups(source, base_job, base)
    rows = sweep.verified(root / "train6_strengths_xy_v1", plan, jobs[task, arm], base)
    return _read_trajectories(rows, n)


def _read_trajectories(rows, n):
    directory = Path(rows[0]["directory"]) / "trajectories"
    result = {}
    for path in sorted(directory.glob("*.json")):
        traj = cf.read_json(path)
        i = traj["pick_guidance"]["init_state_id"]
        if i in result or traj["status"] != "valid" or traj["episode_index"] != i:
            raise ValueError(f"Invalid or duplicate episode init={i} at {path}")
        result[i] = traj
    if set(result) != {row["init"] for row in rows}:
        raise ValueError("Missing rollout trajectories in " + str(directory))
    return {i: result[i] for i in sorted(result)[:n]}
