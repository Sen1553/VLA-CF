"""Diagnose Train6 XY guidance using local on/off queries and paired simulator branches.

Use pick_scorer/train6_diagnostics.bash from the repository root. The simulation
and OpenPI stages run in different Python environments, one model at a time.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from eval import cf19_online as cf, cf19_train_probe as probe
from eval import object02_gradients as fixed, train6_sources as sources
from eval import train6_capture as sim, train6_direction_metrics as metrics
from eval.collect_pick_data import _check_linux_host
from eval.object02_fixed_replay import open_scene


TASKS = ("object01", "ood11", "spatial02", "spatial05")
PHASE_TASKS = ("ood11", "spatial02", "spatial05")
MODELS = ("aligned", "C_last")
ARRAYS = ("image", "wrist_image", "state")
ATOL = 1e-5


def _objects(spec):
    ids = [c.split()[1] for c in spec["spec"]["conditions"]]
    target = spec["target"]
    if len(ids) != len(set(ids)) or target not in ids or len(ids) < 2:
        raise ValueError("Incomplete or ambiguous comparison set for " + spec["prompt"])
    return [target] + [x for x in ids if x != target]


def _capture(scene, spec, traj, starts, folder, record, calibration):
    ids = _objects(spec)
    result = sim.capture(scene, spec, traj, starts, ids, ATOL)
    fixed._check_controller(scene, calibration)
    windows = result["windows"]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "obs.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **{k: np.stack([w.pop(k) for w in windows]) for k in ARRAYS})
    path.with_suffix(".tmp").replace(path)
    for w in windows:
        for k, value in w.items():
            if isinstance(value, np.ndarray):
                w[k] = value.tolist()
    log = traj["pick_guidance"]
    fixed._save(folder / "capture.json", dict(record, **result, objects=ids,
                obs_sha=cf.file_sha256(path), stop_step=log["stop_step"], picked=log["picked_object"],
                following=log["following_success"], touch=traj["following"]["touched"]))


def predict(evaluator, obs, frame, prompt, action_atol):
    """Use only the frames, prompt and noise key for sampling. Check logged prefixes separately."""
    result = []
    for i, w in enumerate(frame["windows"]):
        key = w["guidance_query_key"]
        pair = evaluator(**{k: obs[k][i] for k in ARRAYS}, prompt=prompt, key=key)
        actual = pair["guided" if w["guidance_enabled"] else "base"]
        n = w["executed_steps"]
        expected = np.asarray(w["actions"])[:n]
        error = float(np.max(np.abs(actual[:n] - expected)))
        if (not np.isfinite(error) or error > action_atol
                or np.any((actual[:n, 6] > 0) != (expected[:, 6] > 0))):
            raise ValueError(f"Recorded action mismatch at t={w['step']}, key={key}, max difference "
                             f"{error:.7g}. Check policy weights, code, observations and RNG before replay.")
        result.append(dict(step=w["step"], max_action_error=error,
                           **{k: np.asarray(v).tolist() for k, v in pair.items()}))
    return result


def _branch(scene, spec, traj, frame, scores, matrix, path, calibration, *, oracle_lookahead=False):
    ids = frame["objects"]
    if [x["step"] for x in scores] != [x["step"] for x in frame["windows"]]:
        raise ValueError("Predictions do not belong to the captured queries")
    output = []
    for i, (w, pred) in enumerate(zip(frame["windows"], scores)):
        _check_linux_host()
        if oracle_lookahead and (i % 5 == 0 or i == len(scores)-1):
            print(f"  Query {i+1}/{len(scores)} t={w['step']}", flush=True)
        commands = {k: pred[k] for k in ("base", "guided")}
        traces = sim.replay_commands(scene, spec, traj, w["step"], ids, ATOL, commands,
                                     full_base=oracle_lookahead)
        row = metrics.measure(ids, matrix, w, pred, traces)
        if oracle_lookahead:
            row.update(metrics.oracle_alignment(matrix, w, pred, traces["base_lookahead"]))
        # Only the sampled action prefix from the active branch is in the original log.
        original = traces["guided" if w["guidance_enabled"] else "base"]
        if len(original)-1 < w["executed_steps"]:
            raise ValueError("Active branch stopped earlier than recorded")
        row["replay_error_mm"] = float(1000*np.linalg.norm(
            np.asarray(original[w["executed_steps"]]["eef"])-w["endpoint"]))
        if row["replay_error_mm"] > 1000*ATOL:
            raise ValueError(f"Executed branch endpoint differs at t={w['step']} by {row['replay_error_mm']} mm")
        output.append(dict(metrics=dict(row, last_query=i == len(scores)-1), branches=traces))
    fixed._check_controller(scene, calibration)
    fixed._save(path, dict(score_digest=cf.digest(scores), frame=cf.digest(frame), output=output))


def run(args):
    train = args.work_dir / "train6_s3_h0_seed7"
    data = sources.load_plan(train)
    phases = args.strength is not None
    strength = args.strength if phases else 3
    schema = f"train6_direction_s{strength}_xy_v1" if phases else "train6_direction_xy_v1"
    root = args.work_dir / schema
    if args.all_queries and not phases:
        root = root / "all_queries"
    if args.no_trace:
        root = root / "no_trace"
    plan = dict(schema=schema, source=cf.digest(data), seed=data["seed"],
                models=data["models"], pi=str(args.pi.resolve()), starts=None if args.all_queries else [0, 15, 30],
                action_atol=args.action_atol, trace=not args.no_trace, replay_atol=ATOL,
                **sources.response(data, fixed.CALIBRATION / "jacobian.npz"))
    if phases:
        plan["strength"] = strength
        if strength != 3:
            sweep = sources.load_strength_plan(args.work_dir, data)
            plan["sweep"] = cf.digest(sweep)
        models = {cf.arm_name(m, strength, 0): (m,) for m in MODELS}
    else:
        models = {arm: MODELS if arm == "baseline" else (arm.split("_s3")[0],) for arm in probe.ARMS}
    if not all((args.pi / name).is_dir() for name in ("params", "assets")):
        raise ValueError("Set CF19_PI to your local pi05_libero checkpoint before sourcing")
    manifest = root / "plan.json"
    if manifest.exists():
        if fixed._load(manifest) != plan:
            raise ValueError("Different settings, data or models at " + str(root))
    elif args.stage == "prepare":
        fixed._save(manifest, plan)
    elif args.stage != "check":
        raise ValueError("Run prepare first for " + str(root))
    calibration = fixed._check_scene(plan) if args.stage in ("check", "prepare", "replay") else None
    evaluator = None
    episodes, paths, windows = [], [], []
    checked = cached = completed = queries = 0
    for task in args.tasks:
        spec = data["tasks"][task]
        with ExitStack() as stack:
            scene = None
            for arm, heads in models.items():
                if args.stage == "score" and args.model not in heads:
                    continue
                records = (sources.strength_episodes(args.work_dir, data, sweep, task, arm, args.n) if strength != 3
                           else sources.episodes(train, data, task, arm, args.n))
                for init, traj in records.items():
                    ident = dict(task=task, arm=arm, init=init)
                    folder = root / "cases" / task / arm / f"i{init:03d}"
                    record = dict(ident, plan=cf.digest(plan), trajectory=cf.digest(traj))
                    starts = sim.query_steps(traj, plan["starts"])
                    if phases and traj["pick_guidance"]["arm"] != "guided":
                        raise ValueError(f"Expected S{strength} guided trajectory")
                    checked += 1
                    queries += len(starts)
                    label = f"{task} {arm} init={init}"
                    if args.stage == "check":
                        continue
                    _check_linux_host()
                    if args.stage == "prepare" and not (folder / "capture.json").exists():
                        print("Capture", label, starts, flush=True)
                        if scene is None:
                            scene = stack.enter_context(open_scene(spec, plan["seed"]))
                        _capture(scene, spec, traj, plan["starts"], folder, record, calibration)
                        completed += 1
                    elif args.stage == "prepare":
                        cached += 1
                    frame = fixed._load(folder / "capture.json", **record)
                    if ([w["step"] for w in frame["windows"]] != starts or frame["objects"] != _objects(spec)
                            or cf.file_sha256(folder / "obs.npz") != frame["obs_sha"]):
                        raise ValueError("Invalid cached frames for " + label)
                    if args.stage == "prepare":
                        continue
                    if args.stage == "summary":
                        line, episode = metrics.path_rows(ident, frame)
                        paths.extend(line)
                        episodes.append(episode)
                    for model in ((args.model,) if args.stage == "score" else heads):
                        source = dict(frame=cf.digest(frame), model=model)
                        scores = folder / (model + "_scores.json")
                        branch = folder / (model + "_branches.json")
                        if args.stage == "score" and not scores.exists():
                            print("Predict", model, label, starts, flush=True)
                            if evaluator is None:
                                from eval.train6_policy import build
                                evaluator = build(args.pi, Path(data["models"][model]["path"]),
                                                  seed=data["seed"], trace=plan["trace"], strength=strength)
                            with np.load(folder / "obs.npz", allow_pickle=False) as arrays:
                                output = predict(evaluator, dict(arrays), frame, spec["prompt"], args.action_atol)
                            fixed._save(scores, dict(source, scores=output))
                            completed += 1
                        elif args.stage == "score":
                            cached += 1
                        preds = fixed._load(scores, **source)["scores"]
                        if args.stage == "score":
                            continue
                        if args.stage == "replay" and not branch.exists():
                            print("Replay", model, label, starts, flush=True)
                            if scene is None:
                                scene = stack.enter_context(open_scene(spec, plan["seed"]))
                            _branch(scene, spec, traj, frame, preds, plan["matrix"], branch, calibration,
                                    oracle_lookahead=phases)
                            completed += 1
                        elif args.stage == "replay":
                            cached += 1
                        outcome = fixed._load(branch, score_digest=cf.digest(preds), frame=source["frame"])["output"]
                        if [q["metrics"]["step"] for q in outcome] != starts:
                            raise ValueError("Incomplete branch coverage for " + label)
                        for q in outcome:
                            windows.append(dict(ident, model=model, target=spec["target"], **q["metrics"]))
    print(f"{args.stage} S{strength} | trajectories={checked} queries={queries} new={completed} cached={cached}")
    if args.stage == "summary":
        report = metrics.report
        if phases:
            from eval.train6_s7_metrics import report
        tag = "" if tuple(args.tasks) == (PHASE_TASKS if phases else TASKS) else "_" + "_".join(args.tasks)
        report(root / "reports" / (f"n{args.n:02d}" + tag), plan, windows, paths, episodes)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "prepare", "score", "replay", "summary"))
    p.add_argument("--work-dir", type=Path, required=True, help="Existing layout_xy_v1 directory")
    p.add_argument("--pi", type=Path, required=True)
    p.add_argument("--n", type=int, choices=range(1, 6), default=5)
    p.add_argument("--tasks", nargs="+", choices=TASKS)
    p.add_argument("--strength", type=int, choices=(3, 5, 7),
                   help="Compare both guided streams to local Oracle at every query. Omit for legacy S3.")
    p.add_argument("--model", choices=MODELS, help="Score one model per process")
    p.add_argument("--all-queries", action="store_true", help="All queries up to the first close")
    p.add_argument("--no-trace", action="store_true", help="Omit the five raw flow gradients in a separate cache")
    p.add_argument("--action-atol", type=float, default=1e-5, help="Absolute raw action tolerance for log parity")
    args = p.parse_args(argv)
    if args.strength is not None:
        args.tasks = args.tasks or PHASE_TASKS
        args.all_queries = True
        if args.no_trace or not set(args.tasks).issubset(PHASE_TASKS):
            p.error("Phase comparison requires flow traces and only supports ood11, spatial02 and spatial05")
    else:
        args.tasks = args.tasks or TASKS
    if (args.stage == "score") != bool(args.model):
        p.error("Supply --model only for the score stage")
    if not np.isfinite(args.action_atol) or args.action_atol < 0 or len(set(args.tasks)) != len(args.tasks):
        p.error("Use a finite nonnegative tolerance and distinct tasks")
    run(args)


if __name__ == "__main__":
    main()
