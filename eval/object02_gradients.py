"""Compare Full and Aligned under three prompts on fixed Object02 development windows.

Run check/prepare with the simulation environment and score with the OpenPI
environment. The two processes exchange verified, per-initial-state files.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from eval import cf19_online as cf, object02_axes as axes
from eval.object02_gradient_metrics import NAMES, report
from pick_scorer.common import file_sha256, read_json, write_json
from pick_scorer.fixed_prompt_gradients import FixedPromptGradients, validate_checkpoints


DEST = axes.RUN / "object02_prompt_gradients_v1"
CALIBRATION = axes.RUN / "jacobian_xy_r005_seed7"
HEADS = {"full": axes.NEW, "aligned": axes.ALIGNED}
IDS = [name + "_1" for name in NAMES]
PROMPTS = ["pick up the " + name.replace("_", " ") + " and place it in the basket" for name in NAMES]
INPUTS = ("image", "wrist_image", "state", "actions")
EVIDENCE = ("goals", "endpoint", "start_eef")
SCHEMA = "object02_baseline_prompt_gradients_v1"


def source_plan(starts, atol):
    dev = read_json(axes.SOURCE / "plan.json")
    spec = dev["tasks"][axes.TASK]
    local = cf.catalog()[axes.TASK]
    text = (cf.LIB / "bddl_files" / local["task_key"]).read_text(encoding="utf-8")
    if (dev["schema"] != cf.PROCEDURE or dev["seed"] != 7 or dev["batch_size"] != 5
            or spec != dict(local, bddl=hashlib.sha256(text.encode()).hexdigest())
            or spec["role"] != "online_dev" or spec["prompt"] != PROMPTS[0] or spec["target"] != IDS[0]
            or not all(f"in {obj} basket_1_contain_region" in spec["spec"]["conditions"] for obj in IDS)):
        raise ValueError("Expected the original CF19 Object02 development task, objects and prompt")
    records = validate_checkpoints(HEADS)
    models = {k: dict(sha=file_sha256(path), epoch=records[k]["epoch"]) for k, path in HEADS.items()}
    if any(records[k]["preferences_fingerprint"] != dev["fingerprint"]
           or any(dev["models"][k][field] != value for field, value in desc.items())
           for k, desc in models.items()):
        raise ValueError("Scorer checkpoints differ from the development experiment")
    training = records["aligned"]["training_config"]["gradient_alignment"]
    path = CALIBRATION / "jacobian.npz"
    sha = file_sha256(path)
    expected = dict(plan_id=training["plan_id"], preferences_fingerprint=dev["fingerprint"],
                    horizon=5, axes="xy", order="step_then_axis", units="mm/raw_command", split="train")
    with np.load(path, allow_pickle=False) as data:
        matrix = data["J"]
        if (training["method"] != "full" or training["model_sha256"] != sha
                or matrix.shape != (2, 10) or not np.isfinite(matrix).all()
                or any(data[key].item() != value for key, value in expected.items())):
            raise ValueError("The XY Jacobian does not match Aligned training")
    return dev, dict(schema=SCHEMA, development=cf.digest(dev), task=spec, seed=dev["seed"],
                     models=models, calibration=training["plan_id"], jacobian_sha=sha, matrix=matrix.tolist(),
                     object_ids=IDS, prompts=PROMPTS, starts=starts, atol=atol)


def select_windows(traj, starts):
    log, steps = traj["pick_guidance"], traj["steps"]
    queries = {q["step"] for q in log["queries"]}
    stop = log["stop_step"]
    keep, skipped = [], []
    for t in starts:
        if stop is not None and t + 5 > stop:
            reason = "at_or_after_first_close"
        elif t + 5 > len(steps):
            reason = "incomplete"
        elif t not in queries:
            raise ValueError(f"Missing pre-close policy query at step {t}")
        else:
            actions = np.asarray([r["action"] for r in steps[t:t+5]], float)
            if actions.shape != (5, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Malformed actions at step {t}")
            if np.max(np.abs(actions[:, :3])) <= 1.0:
                keep.append(t)
                continue
            reason = "xyz_out_of_range"
        skipped.append(dict(step=t, reason=reason))
    return keep, skipped


def baseline(dev, n, task=axes.TASK):
    if dev["tasks"][task]["role"] != "online_dev":
        raise ValueError("Fixed window diagnostics require a development task")
    seen, groups = set(), set()
    for job in cf.schedule(dev, "dev", dev["choices"]):
        if job["task"] != task or job["arm"] != "baseline" or job["start"] >= n:
            continue
        rows = cf.read_batch(axes.SOURCE, "dev", dev, job, verify=True)
        paths = (Path(rows[0]["directory"]) / "trajectories").glob("*.json")
        by_init = {}
        for path in paths:
            traj = read_json(path)
            by_init[traj["pick_guidance"]["init_state_id"]] = traj
        for row in rows:
            init = row["init"]
            if init >= n:
                continue
            if row["status"] != "valid" or init in seen or row["group"] in groups:
                raise ValueError(f"Invalid or duplicate baseline init={init}")
            seen.add(init)
            groups.add(row["group"])
            yield init, by_init[init]
    if seen != set(range(n)):
        raise ValueError("Missing baseline initial states")


def _check_scene(plan):
    import yaml
    from eval import pick_jacobian_replay as cal

    config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    paths = yaml.safe_load(config.read_text(encoding="utf-8"))
    for key, folder in (("bddl_files", "bddl_files"), ("init_states", "init_files"),
                        ("assets", "assets"), ("conditions", "conditions")):
        if Path(paths[key]).resolve() != (cf.LIB / folder).resolve():
            raise ValueError(f"Wrong LIBERO {key} in {config}")
    calibration = cal.load_plan(CALIBRATION)
    if cal._digest(calibration) != plan["calibration"]:
        raise ValueError("Controller calibration plan differs from Aligned training")
    return calibration


def _check_controller(scene, calibration):
    from eval.collect_pick_data import _controller_config_json
    from eval.pick_jacobian_replay import _check_controller

    env = scene.sim
    actual = dict(control_freq=float(env.env.control_freq), config=json.loads(_controller_config_json(env.robots[0])))
    expected = next(iter(calibration["controllers_by_task"].values()))
    _check_controller(expected, actual, calibration["settings"]["controller_compatibility"], scene.task_key)


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(value, digest=cf.digest(value)))


def _load(path, **expected):
    value = read_json(path)
    if value.pop("digest") != cf.digest(value) or any(value[k] != v for k, v in expected.items()):
        raise ValueError(f"Damaged or stale {path}. Use a separate --work-dir for a different run.")
    return value


def _paths(root, init):
    name = f"i{init:03d}"
    return root / "frames" / (name + ".npz"), root / "frames" / (name + ".json"), root / "scores" / (name + ".json")


def _verify_frames(path, receipt):
    if receipt["starts"] and file_sha256(path) != receipt["sha"]:
        raise ValueError("Cached frame data changed: " + str(path))


def prepare(args):
    from eval.object02_fixed_replay import capture

    if args.stage == "check" and (not args.pi or not all((args.pi / part).is_dir() for part in ("params", "assets"))):
        raise ValueError("Set CF19_PI to the pi05_libero directory containing params and assets")
    dev, plan = source_plan(args.starts, args.atol)
    calibration = _check_scene(plan)
    prepare_cache(args, plan, calibration, baseline(dev, args.n), capture)


def prepare_cache(args, plan, calibration, episodes, capture, *, paired=False):
    """Stream verified episodes to disk. Only a physical intervention may omit extra rows."""
    from eval.collect_pick_data import _check_linux_host
    from eval.object02_fixed_replay import open_scene

    root = args.work_dir
    path = root / "plan.json"
    check = args.stage == "check"
    if path.exists():
        if _load(path) != plan:
            raise ValueError("Different diagnostic plan. Select a new --work-dir.")
    elif not check:
        _save(path, plan)
    count = cached = 0
    skipped = Counter()
    with ExitStack() as stack:
        scene = None
        for init, traj in episodes:
            starts, omit = select_windows(traj, args.starts)
            skipped.update(r["reason"] for r in omit)
            count += len(starts)
            frame, meta, _ = _paths(root, init)
            record = dict(init=init, plan=cf.digest(plan), source=cf.digest(traj),
                          group=traj["pick_guidance"]["split_group_id"])
            if meta.exists():
                rec = _load(meta, **record)
                extra = rec["skipped"][len(omit):]
                lost = {r["step"] for r in extra}
                if (rec["skipped"][:len(omit)] != omit or not lost.issubset(starts) or len(lost) != len(extra)
                        or (lost and not plan.get("swap_xy")) or rec["starts"] != [s for s in starts if s not in lost]):
                    raise ValueError(f"Window selection changed in {meta}")
                count -= len(extra)
                skipped.update(r["reason"] for r in extra)
                _verify_frames(frame, rec)
                cached += 1
                continue
            if check:
                continue
            sha = None
            if starts:
                _check_linux_host()
                if scene is None:
                    scene = stack.enter_context(open_scene(plan["task"], plan["seed"]))
                print(f"Replay {plan.get('name', 'object02')} init={init} starts={starts}")
                rows = capture(scene, plan["task"], traj, starts, plan["object_ids"], args.atol)
                _check_controller(scene, calibration)
                if len(rows) != len(starts):
                    raise ValueError("Capture must return a result for every requested start")
                if plan.get("swap_xy"):
                    extra = [dict(step=t, reason=r["skip_reason"]) for t, r in zip(starts, rows) if "skip_reason" in r]
                    omit.extend(extra)
                    skipped.update(r["reason"] for r in extra)
                    count -= len(extra)
                    starts = [t for t, r in zip(starts, rows) if "skip_reason" not in r]
                    rows = [r for r in rows if "skip_reason" not in r]
            if starts:
                frame.parent.mkdir(parents=True, exist_ok=True)
                temp = frame.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **{k: np.stack([r[k] for r in rows]) for k in INPUTS + EVIDENCE})
                temp.replace(frame)
                sha = file_sha256(frame)
            _save(meta, dict(record, starts=starts, skipped=omit, sha=sha))
    encodings = count * len(plan["prompts"]) * (2 if paired else 1)
    print(f"{args.stage}: baseline states={args.n} cached={cached} windows={count} "
          f"prompt encodings={encodings} skipped={dict(skipped)}")
    # A multi-task paired diagnostic includes zero-coverage tasks in its report.
    if not count and not paired:
        if plan.get("swap_xy"):
            raise ValueError(f"No valid paired swap windows. Rejections: {dict(skipped)}. "
                             f"Check the cache in {root} and per-window diagnostics before scoring.")
        raise ValueError("No complete pre-close windows in the selected range")


def score(args, plan, scorer=None):
    from eval.collect_pick_data import _check_linux_host

    if scorer is not None and scorer.checkpoint_sha256 != {k: v["sha"] for k, v in plan["models"].items()}:
        raise ValueError("Different checkpoints between tasks")
    for init in range(args.n):
        frame, meta, path = _paths(args.work_dir, init)
        rec = _load(meta, init=init, plan=cf.digest(plan))
        _verify_frames(frame, rec)
        key = dict(init=init, plan=rec["plan"], receipt=cf.digest(rec), group=rec["group"], skipped=rec["skipped"])
        if path.exists():
            _load(path, **key)
            continue
        windows = []
        if rec["starts"]:
            _check_linux_host()
            if scorer is None:
                print("Loading frozen pi05_libero and two heads. First computation includes JAX compilation.")
                scorer = FixedPromptGradients(args.pi, HEADS)
                if scorer.checkpoint_sha256 != {k: v["sha"] for k, v in plan["models"].items()}:
                    raise ValueError("Changed scorer since preparation")
            print(f"Scoring init={init} starts={rec['starts']}")
            with np.load(frame, allow_pickle=False) as data:
                arrays = {k: data[k] for k in INPUTS + EVIDENCE}
            for i, t in enumerate(rec["starts"]):
                inputs = {k: arrays[k][i] for k in INPUTS}
                outputs = scorer.score(inputs, plan["prompts"])
                models = {k: {field: v.tolist() for field, v in result.items()} for k, result in outputs.items()}
                geometry = {k: arrays[k][i].tolist() for k in EVIDENCE}
                windows.append(dict(init=init, step=t, models=models, actions=inputs["actions"].tolist(), **geometry))
        _save(path, dict(key, windows=windows))
    return scorer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "prepare", "score", "summary"))
    parser.add_argument("--work-dir", type=Path, default=DEST)
    parser.add_argument("--pi", type=Path, help="Local pi05_libero directory (score stage)")
    parser.add_argument("--n", type=int, default=50, help="First N baseline initial states, 1 through 50")
    parser.add_argument("--starts", nargs="+", type=int, default=[0, 15, 30], help="Zero-based pre-close query offsets")
    parser.add_argument("--atol", type=float, default=1e-5, help="Per-coordinate replay tolerance in metres")
    args = parser.parse_args(argv)
    if (not 1 <= args.n <= 50 or args.starts != sorted(set(args.starts))
            or any(t < 0 or t % 5 for t in args.starts) or not np.isfinite(args.atol) or args.atol < 0):
        parser.error("Use n=1..50, ordered unique nonnegative multiples of 5 and a finite nonnegative atol")
    if args.stage in ("check", "prepare"):
        return prepare(args)
    plan = _load(args.work_dir / "plan.json", schema=SCHEMA, prompts=PROMPTS, object_ids=IDS)
    if args.stage == "score":
        if not args.pi or not (args.pi / "params").is_dir():
            parser.error("Pass the pi05_libero directory via --pi")
        if args.starts != plan["starts"] or args.atol != plan["atol"]:
            parser.error("Use the same --starts and --atol as prepare")
        score(args, plan)
    cases = [_load(_paths(args.work_dir, i)[2], init=i, plan=cf.digest(plan)) for i in range(args.n)]
    report(args.work_dir / "reports" / f"n{args.n:02d}", plan, cases)


if __name__ == "__main__":
    main()
