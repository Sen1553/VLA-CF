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
