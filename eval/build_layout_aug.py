"""Plan, replay and audit paired train-only layout changes. No policy or VLM calls."""

import argparse
from collections import Counter
from itertools import groupby
import json
import os
from pathlib import Path

import h5py
import numpy as np

from eval import layout_plan, layout_replay, pick_jacobian_replay as calibration
from eval import replay_pick_guidance as player
from eval.collect_pick_data import _check_linux_host
from eval.pick_action_windows import load_window
from eval.pick_instruction_catalog import candidate_ids
from eval.validate_pick_jacobian_directions import _inputs
from pick_scorer.build_gradient_labels import _direction, _verify_controller, distractor_labels
from pick_scorer.common import file_sha256, preference_fingerprint
from pick_scorer.data import PairIndex

SCHEMA = "cf19_layout_v1"


def _train(directory, fingerprint):
    if preference_fingerprint(directory) != fingerprint:
        raise ValueError("Use the original preferences from this Jacobian calibration")
    index = PairIndex(directory, "train")
    held_out = {w["split_group_id"] for split in ("validation", "test")
                for w in PairIndex(directory, split).windows.values()}
    if held_out.intersection(w["split_group_id"] for w in index.windows.values()):
        raise ValueError("Reset group shared across training and evaluation")
    return index


def plan(args):
    root = args.work_dir
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Use a new layout directory or resume with replay: " + str(root))
    _, models, fit = _inputs(args.jacobian_dir, None)
    if fit["axes"] != "xy" or fit["xyz_limit"] != 1:
        raise ValueError("Layout v1 requires a calibrated XY controller with xyz_limit=1")
    index = _train(args.preferences_dir, fit["preferences_fingerprint"])
    pilot = args.mode == "pilot"
    settings = dict(seed=args.seed, pilot=pilot, windows_per_trajectory=args.windows_per_trajectory,
                    max_alternatives=args.max_alternatives, min_angle_deg=args.min_angle_deg,
                    inits_per_task=args.inits_per_task if args.inits_per_task is not None else (5 if pilot else None))
    checks = dict(atol=args.atol, layout_atol=args.layout_atol, min_visible_pixels=args.min_visible_pixels,
                  rgb_mae=args.rgb_mae)
    if (args.seed < 0 or not np.isfinite(list(checks.values())).all() or args.atol <= 0
            or not 0 < args.layout_atol <= .005 or args.min_visible_pixels < 1 or not 0 <= args.rgb_mae <= 255):
        raise ValueError("Invalid replay tolerances, pixel count or seed")
    rows, stats = layout_plan.plan_windows(index, **settings)
    record = dict(schema=SCHEMA, mode=args.mode, preferences_dir=str(index.preferences_dir),
                  preferences_fingerprint=fit["preferences_fingerprint"], jacobian_dir=str(args.jacobian_dir.resolve()),
                  model_sha256=fit["model_sha256"], matrix=models["full"].tolist(), plan_id=fit["plan_id"],
                  settings=settings, checks=checks, summary=stats, rows=rows)
    if preference_fingerprint(index.preferences_dir) != record["preferences_fingerprint"]:
        raise ValueError("Preferences changed during planning")
    calibration._save(root / "plan.json", record)
    for key, counts in stats["tasks"].items():
        print(key.split("-")[0], counts["selected"], "/", counts["eligible"], "eligible windows")
    print(args.mode, "planned", len(rows), "of", stats["eligible"], "windows. Saved", root / "plan.json")
    if not rows:
        raise ValueError("No eligible train windows. Inspect plan.json summary/tasks rejected counts.")


def load_plan(root):
    plan = calibration._load(root / "plan.json")
    if (plan["schema"] != SCHEMA or plan["mode"] not in ("pilot", "full") or
            len(set(row["window_id"] for row in plan["rows"])) != len(plan["rows"]) or
            any(row["split"] != "train" for row in plan["rows"])):
        raise ValueError("Invalid train-only layout plan")
    return plan


def _stem(row):
    return "cases/" + calibration._digest(row)[:24]


def cases(root, plan):
    """One receipt per window, bound to plan and frame bytes; missing receipts are resumable."""
    identity = calibration._digest(plan)
    for row in plan["rows"]:
        path = root / (_stem(row) + ".json")
        if not path.exists():
            yield row, None
            continue
        record = calibration._load(path)
        if (record["plan"] != identity or record["window_id"] != row["window_id"]
                or record["status"] not in ("complete", "skipped")):
            raise ValueError("Wrong layout receipt: " + str(path))
        if record["status"] == "complete":
            if (record["alternative"] not in row["alternatives"] or record["frame"] != _stem(row) + ".npz"
                    or file_sha256(root / record["frame"]) != record["sha256"]):
                raise ValueError("Invalid paired layout frame: " + str(path))
        yield row, record


def _frame(group, window, alt, replay, matrix, min_angle):
    """Two images × two prompts, always in layout-major order. No preference labels."""
    t = window["window_start"]
    original = load_window(group, window["policy_query_id"])
    if not np.array_equal(original["actions"], replay["actions"]):
        raise ValueError("Changed controller commands")
    goals = np.stack([replay["original_goals"], replay["goals"]])
    endpoints = np.stack([group["obs/ee_pos"][t + 5], replay["endpoint"]])
    names = replay["object_names"]
    positions = [dict(zip(names, v)) for v in goals]
    try:
        layout_plan.validate_layout(group, alt, *positions)
    except ValueError as exc:
        raise player.ReplayMismatch("invalid_binding_or_layout") from exc
    legal = candidate_ids(group)
    targets = alt["targets"]
    directions, rivals, bearings = [], [], []
    for pos, endpoint in zip(positions, endpoints):
        for target in targets:
            angle = layout_plan._bearing(pos[target], endpoint)
            direction, reason = _direction(matrix, pos[target], endpoint, 0.)
            if reason or angle is None:
                raise player.ReplayMismatch("degenerate_direction")
            bearings.append(angle)
            directions.append(direction)
            rivals.append(distractor_labels(matrix, legal, target, pos, endpoint, 0.))
    if min(abs((bearings[i] - bearings[j] + 180) % 360 - 180)
           for i, j in ((0, 1), (2, 3), (0, 2), (1, 3))) < min_angle:
        raise player.ReplayMismatch("insufficient_direction_change")
    other, valid, ids = map(np.asarray, zip(*rivals))
    return dict(image=np.stack([original["image"], replay["image"]]),
                wrist_image=np.stack([original["wrist_image"], replay["wrist_image"]]),
                state=np.asarray(original["state"], np.float32), actions=original["actions"].astype(np.float32),
                endpoint=endpoints, goals=goals, object_names=np.asarray(names),
                gradient_target=np.asarray(directions, np.float32), gradient_distractors=other,
                gradient_distractor_mask=valid, distractor_ids=ids)


def _attempt(root, plan, identity, row, window, env, group, config):
    stem = _stem(row)
    record = dict(plan=identity, window_id=row["window_id"], status="skipped", reasons=[],
                  contact_policy=layout_replay.CONTACT_POLICY, contact_failures=[])
    for number, option in enumerate(row["alternatives"], 1):
        try:
            result = layout_replay.replay_window(env, group, config, window, option["groups"],
                                                 targets=option["targets"], **plan["checks"])
            arrays = _frame(group, window, option, result, np.asarray(plan["matrix"]),
                            plan["settings"]["min_angle_deg"])
        except player.ReplayMismatch as exc:
            if str(exc).endswith("segmentation_unavailable"):
                raise RuntimeError("Offscreen renderer does not expose segmentation for visibility checks") from exc
            record["reasons"].append(str(exc))
            if hasattr(exc, "detail"):
                detail = dict(exc.detail, alternative=number, reason=str(exc))
                print("Contact:", json.dumps(detail, allow_nan=False), flush=True)
                record["contact_failures"].append(detail)
            continue
        relative = stem + ".npz"
        tmp = root / (stem + ".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(str(tmp), str(root / relative))
        record.update(status="complete", frame=relative, sha256=file_sha256(root / relative),
                      alternative=option, diagnostics=result["diagnostics"])
        for branch, metrics in result["diagnostics"].items():
            peak = max(((depth, step, name) for step, depths in enumerate(metrics.get("warmup_depths_m", []))
                        for name, depth in depths.items()), default=None)
            if peak and peak[0] > layout_replay._PENETRATION_M:
                print("{} warmup step={} {} peak={:.3f} mm, settled checks passed".format(
                    branch, peak[1], peak[2], peak[0] * 1000), flush=True)
        break
    calibration._save(root / (stem + ".json"), record)
    return record


def replay(args):
    root = args.work_dir
    spec = load_plan(root)
    index = _train(spec["preferences_dir"], spec["preferences_fingerprint"])
    cal, _, fit = _inputs(Path(spec["jacobian_dir"]), None)
    if fit["plan_id"] != spec["plan_id"] or fit["model_sha256"] != spec["model_sha256"]:
        raise ValueError("Controller fit changed after planning")
    if args.limit < 0:
        raise ValueError("--limit counts new windows and must be nonnegative")
    identity = calibration._digest(spec)
    pending = []
    for row, receipt in cases(root, spec):
        if args.suite and calibration._suite(row["task_key"]) != args.suite:
            continue
        if args.retry_skipped:
            if receipt is not None and receipt["status"] == "skipped":
                pending.append(row)
        elif receipt is None:
            pending.append(row)
    todo = pending[:args.limit or None]
    print("Retry skipped" if args.retry_skipped else "Pending", len(pending), "running", len(todo), flush=True)
    (root / "cases").mkdir(exist_ok=True)
    counts = Counter()
    for sid, selected in groupby(todo, key=lambda row: row["source_id"]):
        calibration._verify_file(index, sid)
        with h5py.File(index.source_paths[sid], "r") as handle:
            config = json.loads(handle.attrs["config_json"])
            for task, rows in groupby(selected, key=lambda row: row["task_key"]):
                env = None
                try:
                    for row in rows:
                        _check_linux_host()
                        w = index.windows[row["window_id"]]
                        if any(w[k] != row[k] for k in ("source_id", "task_key", "split_group_id",
                                                        "window_start", "trajectory_id", "split")):
                            raise ValueError("Window identity changed")
                        group = handle["data/" + row["trajectory_id"]]
                        _verify_controller(cal, task, group)
                        print("Replay", task.split("-")[0], sid, row["trajectory_id"],
                              "init", group.attrs["init_state_id"], "t", row["window_start"], flush=True)
                        if env is None:
                            env = player._make_env(group, config)
                        rec = _attempt(root, spec, identity, row, w, env, group, config)
                        counts[rec["status"]] += 1
                        print(rec["status"], rec["reasons"], flush=True)
                finally:
                    if env is not None:
                        env.close()
    print("New windows", dict(counts), "pending in selection", len(pending) - len(todo))


def summarize(args):
    from eval.layout_review import report
    plan = load_plan(args.work_dir)
    report(args.work_dir, plan, list(cases(args.work_dir, plan)), preview_per_task=args.preview_per_task)
    print("Review:", args.work_dir / "review.html")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan")
    p.add_argument("--preferences-dir", type=Path, required=True)
    p.add_argument("--jacobian-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    p.add_argument("--inits-per-task", type=int)
    p.add_argument("--windows-per-trajectory", type=int, default=2)
    p.add_argument("--max-alternatives", type=int, default=3)
    p.add_argument("--min-angle-deg", type=float, default=30.)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--layout-atol", type=float, default=.003)
    p.add_argument("--rgb-mae", type=float, default=0.)
    p.add_argument("--min-visible-pixels", type=int, default=16)
    p.set_defaults(func=plan)
    q = commands.add_parser("replay")
    q.add_argument("--limit", type=int, default=0, help="Maximum windows to process, zero runs the selection")
    q.add_argument("--retry-skipped", action="store_true",
                   help="Only retry existing skipped windows. Keep complete and pending windows untouched.")
    q.add_argument("--suite", choices=calibration.SUITES)
    q.set_defaults(func=replay)
    s = commands.add_parser("summary")
    s.add_argument("--preview-per-task", type=int, default=6)
    s.set_defaults(func=summarize)
    for cmd in (p, q, s):
        cmd.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
