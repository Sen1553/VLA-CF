"""Prepare and resume central-difference probes of the LIBERO controller.

Each sampled query contributes one original replay and two branches per
direction. Keep calibration separate from the held-out guidance evaluator.
"""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import h5py
import numpy as np

from eval import replay_pick_guidance as player
from pick_scorer.common import file_sha256, preference_fingerprint, read_json, write_json
from pick_scorer.data import PairIndex


SUITES = ("object", "ood", "spatial")
SPLITS = ("train", "validation")
VERSION = "pick_jacobian_v2"
PANDA_MOUNTS = {"OnTheGroundPanda", "MountedPanda"}
HORIZON = 5


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, dict(record, digest=_digest(record)))


def _load(path):
    record = read_json(path)
    if record.pop("digest") != _digest(record):
        raise ValueError("Changed or corrupt Jacobian artifact: " + str(path))
    return record


def load_plan(work_dir):
    plan = _load(work_dir / "plan.json")
    if plan["schema"] not in ("pick_jacobian_v1", VERSION):
        raise ValueError("Unsupported calibration plan")
    return plan


def _suite(task):
    return task.split("/", 1)[0].replace("libero_cf_", "")


def _candidates(index, suites, phase):
    # Opponent selection has no effect on the dynamics. A different prompt for
    # the same query must not create another statistical observation.
    unique = {}
    for pair in index.pair_rows:
        if pair["pair_type"] != "instruction_swap":
            continue
        wid = pair["positive_window_id"]
        window = index.windows[wid]
        task = window.get("task_key") or pair.get("task_key", "")
        if task and _suite(task) in SUITES and _suite(task) not in suites:
            continue
        near = pair.get("sampling", {}).get("near")
        if (phase == "approach" and near) or (phase == "near" and not near):
            continue
        unique.setdefault(wid, dict(
            window_id=wid, source_id=window["source_id"], trajectory_id=window["trajectory_id"],
            split=index.split, split_group_id=window["split_group_id"], window_start=window["window_start"],
            target_object_id=index.matches[pair["positive_match_id"]]["scoring_object_id"],
            distractor_object_id=index.matches[pair["negative_match_id"]]["scoring_object_id"]))
    return list(unique.values())


def _balanced(rows, rng):
    """Round robin over tasks, and within each task over distinct initial states."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["task"]][row["split_group_id"]].append(row)

    def interleave(buckets):
        buckets = list(buckets)
        rng.shuffle(buckets)
        while buckets:
            rest = []
            for bucket in buckets:
                item = next(bucket, None)
                if item is not None:
                    yield item
                    rest.append(bucket)
            buckets = rest

    for task in groups.values():
        for bucket in task.values():
            rng.shuffle(bucket)
    return interleave(interleave(map(iter, task.values())) for task in groups.values())


def _verify_file(index, source_id):
    path = index.source_paths[source_id]
    manifest = index.source_manifest[source_id]
    print("Checking HDF5: {}".format(path), flush=True)
    if path.stat().st_size != manifest["size_bytes"] or file_sha256(path) != manifest["sha256"].lower():
        raise ValueError("HDF5 differs from the preference manifest: " + str(path))


def _controller(group):
    return dict(control_freq=float(group.attrs["control_freq"]),
                config=json.loads(group.attrs["controller_config_json"]))


def _check_controller(expected, actual, mode, wid):
    """Only the two LIBERO Panda mounting variants may differ across tasks."""
    left, right = expected["config"], actual["config"]
    diff = []
    if expected["control_freq"] != actual["control_freq"]:
        diff.append("control_freq: {} -> {}".format(expected["control_freq"], actual["control_freq"]))
    for key in sorted(left.keys() | right.keys()):
        if key in left and key in right and left[key] == right[key]:
            continue
        if (key == "robot_name" and mode == "panda-mounts"
                and left.get("type") == right.get("type") == "OSC_POSE"
                and left.get(key) in PANDA_MOUNTS and right.get(key) in PANDA_MOUNTS):
            continue
        diff.append("config.{}: {!r} -> {!r}".format(key, left.get(key, "<missing>"),
                                                       right.get(key, "<missing>")))
    if diff:
        raise ValueError("Incompatible controller or frequency: {} ({})".format(wid, "; ".join(diff)))


def _probe(actions, settings, wid):
    """Draw isotropic directions. Reject saturation instead of clipping one side."""
    dim = len(settings["axes"])
    limit = settings["xyz_limit"]
    if np.max(np.abs(actions[:, :3])) > limit:
        return None
    seed = int(_digest([settings["seed"], wid])[:16], 16)
    rng = np.random.default_rng(seed)
    delta = rng.normal(size=(settings["directions"], HORIZON, dim))
    delta *= settings["step_norm"] / np.linalg.norm(delta, axis=(1, 2), keepdims=True)
    if np.any(np.abs(actions[:, :dim]) + np.abs(delta) > limit):
        return None
    return delta


def _available(index, candidates, settings, verified, rejected):
    available = defaultdict(list)
    by_source = defaultdict(list)
    for row in candidates:
        by_source[row["source_id"]].append(row)
    for sid, rows in sorted(by_source.items()):
        if sid not in verified:
            _verify_file(index, sid)
            verified.add(sid)
        with h5py.File(index.source_paths[sid], "r") as handle:
            config = json.loads(handle.attrs["config_json"])
            for row in rows:
                group = handle["data/" + row["trajectory_id"]]
                task = str(group.attrs["task_key"])
                suite = _suite(config.get("task_suite_name") or task)
                if suite not in settings["suites"]:
                    continue
                w = index.windows[row["window_id"]]
                if w.get("task_key", task) != task or (_suite(task) in SUITES and _suite(task) != suite):
                    raise ValueError("Task/suite mismatch for " + row["window_id"])
                t = row["window_start"]
                end = t + HORIZON
                # A close at action t is visible at observation t+1.
                if w["window_length"] != HORIZON:
                    raise ValueError("Calibration needs recorded five-step queries")
                if np.any(group["actions"][:end, 6] > 0) or np.any(
                        group["label_evidence/grasp_contact"][t:end + 1]):
                    rejected[suite]["close_or_contact"] += 1
                    continue
                if _probe(group["actions"][t:end], settings, row["window_id"]) is None:
                    rejected[suite]["action_bounds"] += 1
                    continue
                available[suite].append(dict(row, suite=suite, task=task))
    return available


def make_plan(preferences_dir, work_dir, *, suites, train_per_suite, validation_per_suite,
              axes, directions, step_norm, xyz_limit, seed, phase, atol, run_json=None,
              controller_compatibility="panda-mounts"):
    if (work_dir / "plan.json").exists() or (work_dir / "cases").exists():
        raise FileExistsError("Use a fresh --work-dir for a new plan, or resume with replay")
    if (min(directions, train_per_suite, validation_per_suite) <= 0
            or not 0 < step_norm <= xyz_limit <= 1 or not np.isfinite(atol) or atol < 0
            or len(set(suites)) != len(suites)):
        raise ValueError("Check counts, unique suites, atol and 0 < step-norm <= xyz-limit <= 1")
    preferences_dir = preferences_dir.resolve()
    fingerprint = preference_fingerprint(preferences_dir)
    if run_json and read_json(run_json)["preferences_fingerprint"] != fingerprint:
        raise ValueError("Different preference indices from --run-json")
    settings = dict(suites=suites, axes=axes, directions=directions, step_norm=step_norm,
                    xyz_limit=xyz_limit, seed=seed, phase=phase, atol=atol,
                    train_per_suite=train_per_suite, validation_per_suite=validation_per_suite,
                    controller_compatibility=controller_compatibility)
    controllers = {}
    plan = dict(schema=VERSION, preferences_dir=str(preferences_dir), preferences_fingerprint=fingerprint,
                settings=settings, windows=[], selection={}, controllers_by_task=controllers)
    verified = set()
    for split, count in zip(SPLITS, (train_per_suite, validation_per_suite)):
        index = PairIndex(preferences_dir, split)
        rejected = defaultdict(Counter)
        rows = _available(index, _candidates(index, suites, phase), settings, verified, rejected)
        for suite in suites:
            rng = random.Random(_digest([seed, split, suite]))
            selected = list(_balanced(rows[suite], rng))[:count]
            counts = dict(requested=count, eligible=len(rows[suite]), selected=len(selected),
                          initial_states=len({r["split_group_id"] for r in selected}),
                          tasks=dict(Counter(r["task"] for r in selected)), rejected=dict(rejected[suite]))
            print("{} {}: {}".format(split, suite, json.dumps(counts, ensure_ascii=False)), flush=True)
            if not selected:
                raise ValueError("No eligible {} {} queries. Check --suites, --phase and index.".format(split, suite))
            if len(selected) < count:
                print("WARNING: using all available windows for {} {}".format(split, suite))
            plan["selection"][split + "/" + suite] = counts
            # Group adjacent rollouts to avoid constructing a renderer per window.
            for row in sorted(selected, key=lambda r: (r["task"], r["source_id"])):
                with h5py.File(index.source_paths[row["source_id"]], "r") as handle:
                    group = handle["data/" + row["trajectory_id"]]
                    player._recording(group, index.windows[row["window_id"]], row)
                    controller = _controller(group)
                    task = row["task"]
                    if task not in controllers:
                        if controllers:
                            reference = next(iter(controllers.values()))
                            _check_controller(reference, controller, controller_compatibility, row["window_id"])
                        controllers[task] = controller
                        print("Controller: {} {} {} {} Hz".format(
                            task, controller["config"].get("robot_name"), controller["config"].get("type"),
                            controller["control_freq"]), flush=True)
                    else:
                        _check_controller(controllers[task], controller, "strict", row["window_id"])
                row["number"] = len(plan["windows"])
                plan["windows"].append(row)
    train_count = sum(r["split"] == "train" for r in plan["windows"])
    if train_count * directions < HORIZON * len(axes):
        raise ValueError("Too few training probes for a full fit. Increase --directions or --train-per-suite.")
    if preference_fingerprint(preferences_dir) != fingerprint:
        raise ValueError("Indices changed during planning")
    _save(work_dir / "plan.json", plan)
    print("Plan: {} windows, {} replay branches. {}".format(
        len(plan["windows"]), len(plan["windows"]) * (1 + 2 * directions), work_dir / "plan.json"))
    return plan


def _case_path(work_dir, row):
    return work_dir / "cases" / row["split"] / row["suite"] / "{:06d}.json".format(row["number"])


def _read_case(path, row, plan_id):
    case = _load(path)
    if (case["plan_id"] != plan_id or case["window_id"] != row["window_id"]
            or case["status"] not in ("complete", "skipped")):
        raise ValueError("Case belongs to another plan: " + str(path))
    return case


def _branches(actions, delta):
    result = {"original": actions}
    for i, change in enumerate(delta):
        for sign, name in ((1, "plus"), (-1, "minus")):
            commands = actions.copy()
            commands[:, :change.shape[1]] += sign * change
            result[name + str(i)] = commands
    return result


def replay(work_dir, *, split, suite=None, limit=0, validate_only=False, retry_skipped=False,
           preferences_dir=None, env_factory=player._make_env):
    plan = load_plan(work_dir)
    settings = plan["settings"]
    if split not in SPLITS or (suite and suite not in settings["suites"]) or limit < 0:
        raise ValueError("Check split, suite and nonnegative limit")
    preferences_dir = preferences_dir or Path(plan["preferences_dir"])
    if preference_fingerprint(preferences_dir) != plan["preferences_fingerprint"]:
        raise ValueError("Preferences changed since planning")
    index = PairIndex(preferences_dir, split)
    plan_id = _digest(plan)
    rows = [r for r in plan["windows"] if r["split"] == split and (not suite or r["suite"] == suite)]
    env, current = None, None
    verified, counts = set(), Counter()
    processed = 0
    try:
        for row in rows:
            path = _case_path(work_dir, row)
            if path.exists() and not validate_only:
                old = _read_case(path, row, plan_id)
                if old["status"] == "complete" or not retry_skipped:
                    counts["cached_" + old["status"]] += 1
                    continue
            if limit and processed >= limit:
                counts["pending"] += 1
                continue
            sid, wid = row["source_id"], row["window_id"]
            if sid not in verified:
                _verify_file(index, sid)
                verified.add(sid)
            window = index.windows[wid]
            with h5py.File(index.source_paths[sid], "r") as handle:
                group = handle["data/" + row["trajectory_id"]]
                if group.attrs["task_key"] != row["task"]:
                    raise ValueError("Task mismatch: " + wid)
                # v1 stored a single exact configuration. Never relax replay checks.
                expected = (plan["controller"] if plan["schema"] == "pick_jacobian_v1"
                            else plan["controllers_by_task"][row["task"]])
                _check_controller(expected, _controller(group), "strict", wid)
                data, actions = player._recording(group, window, row)
                delta = _probe(actions, settings, wid)
                if delta is None:
                    raise ValueError("Action bounds changed since planning: " + wid)
                data["branches"] = _branches(actions, delta)
                processed += 1
                if validate_only:
                    counts["validated"] += 1
                    continue
                key = sid, row["task"]
                config = json.loads(handle.attrs["config_json"])
                if key != current:
                    if env is not None:
                        env.close()
                        env = None
                    env = env_factory(group, config)
                    current = key
                case = dict(plan_id=plan_id, window_id=wid)
                endpoints = {}
                try:
                    for name in data["branches"]:
                        result = player._run_branch(env, group, config, data, name, settings["atol"])
                        endpoints[name] = result["endpoint_m"]
                except player.ReplayMismatch as error:
                    case.update(status="skipped", reason=str(error), branch=name)
                else:
                    case.update(status="complete", deltas=delta.tolist(), endpoints_m=endpoints)
                _save(path, case)
                counts[case["status"]] += 1
                print("[{}/{}] {} {} {} {} {}".format(sum(counts.values()), len(rows), split,
                      row["suite"], wid, case["status"], case.get("reason", "")), flush=True)
    finally:
        if env is not None:
            env.close()
    print("Windows: {} {}".format(len(rows), dict(counts)))
    return dict(counts)


def measurements(work_dir, plan, split):
    """One row per direction. Never silently fit or evaluate an unfinished pilot."""
    settings, plan_id = plan["settings"], _digest(plan)
    dim = len(settings["axes"])
    deltas, shifts, suites, residuals, case_ids = [], [], [], [], []
    coverage = {}
    for suite in settings["suites"]:
        groups, skipped = set(), Counter()
        rows = [r for r in plan["windows"] if r["split"] == split and r["suite"] == suite]
        missing = [r for r in rows if not _case_path(work_dir, r).is_file()]
        if missing:
            raise ValueError("{} {}: {} pending windows. Resume replay first.".format(split, suite, len(missing)))
        for row in rows:
            case = _read_case(_case_path(work_dir, row), row, plan_id)
            case_ids.append(_digest(case))
            if case["status"] == "skipped":
                skipped[case["reason"]] += 1
                continue
            groups.add(row["split_group_id"])
            probes = np.array(case["deltas"], dtype=float)
            if (probes.shape != (settings["directions"], HORIZON, dim)
                    or not np.allclose(np.linalg.norm(probes, axis=(1, 2)), settings["step_norm"], atol=1e-12)):
                raise ValueError("Invalid probe data for " + row["window_id"])
            endpoints = {k: np.array(v, dtype=float)[:dim] * 1000
                         for k, v in case["endpoints_m"].items()}
            for i, delta in enumerate(probes):
                plus, minus = endpoints["plus" + str(i)], endpoints["minus" + str(i)]
                # delta includes the probe radius. Do not divide by it a second time.
                deltas.append(delta)
                shifts.append((plus - minus) / 2)
                residuals.append(np.linalg.norm((plus + minus) / 2 - endpoints["original"]))
                suites.append(suite)
        complete = len(rows) - sum(skipped.values())
        if not complete:
            raise ValueError("No usable {} {} replays: {}".format(split, suite, dict(skipped)))
        coverage[suite] = dict(requested=len(rows), complete=complete, initial_states=len(groups),
                               skipped=dict(skipped))
        if skipped:
            print("WARNING: {} {}: using {}/{} windows. Skips: {}".format(
                split, suite, complete, len(rows), dict(skipped)))
    provenance = dict(plan_id=plan_id, preferences_fingerprint=plan["preferences_fingerprint"],
                      split=split, cases_digest=_digest(case_ids), coverage=coverage,
                      median_center_residual_mm=float(np.median(residuals)))
    return np.asarray(deltas), np.asarray(shifts), np.asarray(suites), provenance
