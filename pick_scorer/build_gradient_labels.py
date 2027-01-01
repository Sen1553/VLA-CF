"""Build offline, per-match action-gradient targets from a frozen controller fit.

Geometry is training supervision only. Nothing here is added to the scorer inputs.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from eval import pick_action_windows as windows
from eval import pick_jacobian_replay as calibration
from eval.pick_instruction_catalog import candidate_ids
from eval.validate_pick_jacobian_directions import _inputs
from .alignment import MAX_DISTRACTORS
from .common import preference_fingerprint
from .data import PairIndex


SCHEMA = "pick_gradient_labels_v1"
SPLITS = ("train", "validation", "test")
METHODS = ("full", "weighted", "uniform")
PHASES = ("approach", "near", "all")


def _near_windows(index):
    # A swap describes this window alone. A cross pair's near flag is the OR
    # of both windows, so prefer swap evidence even if the cross appears first.
    swaps, cross = {}, {}
    for pair in index.pair_rows:
        near = pair.get("sampling", {}).get("near", False)
        if type(near) is not bool:
            raise ValueError("Invalid near flag for " + pair["pair_id"])
        if pair["pair_type"] == "instruction_swap":
            wid = pair["positive_window_id"]
            if swaps.setdefault(wid, near) != near:
                raise ValueError("Inconsistent swap phase for " + wid)
        else:
            for side in ("positive", "negative"):
                wid = pair[side + "_window_id"]
                cross[wid] = cross.get(wid, True) and near
    return {**cross, **swaps}


def _verify_controller(plan, task, group):
    controllers = plan.get("controllers_by_task", {})
    if task in controllers:
        expected, mode = controllers[task], "strict"
    else:
        # Held-out tasks have no calibration rows. Check their action semantics
        # against the training controller without fitting on held-out data.
        first = next(row for row in plan["windows"] if row["split"] == "train")
        expected = controllers[first["task"]] if controllers else plan["controller"]
        mode = plan["settings"].get("controller_compatibility", "strict")
    calibration._check_controller(expected, calibration._controller(group), mode, task)


def _window(group, window, length, names, near, phase, limit):
    wid = window["window_id"]
    if (window["window_length"] != calibration.HORIZON or
            any(windows._text(group.attrs[k]) != window[k] for k in ("scene_id", "split_group_id"))):
        raise ValueError("Trajectory or horizon mismatch: " + wid)
    start, actions = windows._query_window(group, window["policy_query_id"], calibration.HORIZON, length)
    if start != window["window_start"]:
        raise ValueError("Misaligned query: " + wid)
    end = start + calibration.HORIZON
    goals = np.asarray(group["label_evidence/object_positions"][start], dtype=float)
    endpoint = np.asarray(group["obs/ee_pos"][end], dtype=float)
    contact = group["label_evidence/grasp_contact"][start:end + 1]
    gripper = group["actions"][:end, 6]
    if (goals.shape != (len(names), 3) or endpoint.shape != (3,) or len(contact) != end - start + 1
            or not all(np.isfinite(v).all() for v in (goals, endpoint, gripper, contact))):
        raise ValueError("Invalid geometry or contact evidence: " + wid)
    reason = ""
    if (phase == "approach" and near) or (phase == "near" and not near):
        reason = "phase"
    elif np.any(gripper > 0) or np.any(contact):
        reason = "close_or_contact"
    elif np.any(np.abs(actions[:, :3]) > limit):
        reason = "action_bounds"
    return actions.astype(np.float32), dict(zip(names, goals)), endpoint, reason


def _direction(matrix, goal, endpoint, min_distance_mm):
    dim = matrix.shape[0]
    offset = goal[:dim] - endpoint[:dim]
    distance = np.linalg.norm(offset)
    if distance * 1000 <= min_distance_mm:
        return None, "short_distance"
    projected = matrix.T @ (offset / distance)
    norm = np.linalg.norm(projected)
    if not np.isfinite(norm):
        raise ValueError("Nonfinite projected direction")
    if norm == 0:
        return None, "zero_projection"
    return (projected / norm).reshape(calibration.HORIZON, dim), ""


def distractor_labels(matrix, candidates, target, goals, endpoint, min_distance_mm, *, valid_target=True):
    """Project every other legal pick instance at the same action endpoint."""
    candidates = tuple(candidates)
    if (target not in candidates or len(set(candidates)) != len(candidates)
            or not set(candidates).issubset(goals)):
        raise ValueError("Pick candidates disagree with the scoring target or recorded geometry")
    rivals = tuple(name for name in candidates if name != target)
    if len(rivals) > MAX_DISTRACTORS:
        raise ValueError("More than {} distractors in the episode catalog".format(MAX_DISTRACTORS))
    directions = np.zeros((MAX_DISTRACTORS, calibration.HORIZON, matrix.shape[0]), np.float32)
    valid = np.zeros(MAX_DISTRACTORS, bool)
    if valid_target:
        for slot, name in enumerate(rivals):
            direction, reason = _direction(matrix, goals[name], endpoint, min_distance_mm)
            if not reason:
                directions[slot] = direction
                valid[slot] = True
    return directions, valid, rivals + ("",) * (MAX_DISTRACTORS - len(rivals))


def _label_split(index, plan, matrix, settings, verified):
    near = _near_windows(index)
    by_source = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for match in index.matches.values():
        wid = match["window_id"]
        window = index.windows[wid]
        by_source[window["source_id"]][window["trajectory_id"]][wid].append(match)
    for sid, episodes in sorted(by_source.items()):
        source = index.source_paths[sid]
        if source not in verified:
            stat = source.stat()
            calibration._verify_file(index, sid)
            verified[source] = (stat.st_size, stat.st_mtime_ns)
        with h5py.File(source, "r") as handle:
            if windows._text(handle.attrs["schema_version"]) != "libero_cf_pick_v1":
                raise ValueError("Unknown source schema: " + str(source))
            suite = json.loads(handle.attrs["config_json"]).get("task_suite_name")
            for trajectory, queries in episodes.items():
                group = handle["data/" + trajectory]
                task = windows._text(group.attrs["task_key"])
                if not windows._eligible(group) or (suite and calibration._suite(task) in calibration.SUITES
                                                    and calibration._suite(suite) != calibration._suite(task)):
                    raise ValueError("Invalid pick or suite: " + task + "/" + trajectory)
                _verify_controller(plan, task, group)
                length = windows._validate_episode(group)
                names = [windows._text(v) for v in group["object_names"][:]]
                if len(names) != len(set(names)):
                    raise ValueError("Duplicate object ID in " + group.name)
                # Some physical candidates have no unambiguous language alias.
                # The recorded task conditions exclude the destination and fixtures.
                candidates = candidate_ids(group) if settings.get("include_distractors") else None
                for wid, matches in queries.items():
                    window = index.windows[wid]
                    if window.get("task_key", task) != task or window["split"] != index.split:
                        raise ValueError("Task or split mismatch: " + wid)
                    actions, goals, endpoint, reason = _window(
                        group, window, length, names, near[wid], settings["phase"], settings["xyz_limit"])
                    for match in matches:
                        # For negative matches we still ascend toward the named
                        # object, using this match's own trajectory and endpoint.
                        target = match["scoring_object_id"]
                        if match.get("task_key", task) != task or target not in goals:
                            raise ValueError("Task or scoring object mismatch: " + match["match_id"])
                        direction, skip = None, reason
                        if not skip:
                            direction, skip = _direction(matrix, goals[target], endpoint, settings["min_distance_mm"])
                        distractors = None
                        if candidates is not None:
                            distractors = distractor_labels(matrix, candidates, target, goals, endpoint,
                                                            settings["min_distance_mm"], valid_target=not skip)
                        yield match, actions, direction, skip, distractors


def build_gradient_labels(work_dir, preferences_dir, output, *, model_dir=None, method="full",
                          splits=("train", "validation"), phase="approach", min_distance_mm=0., xyz_limit=None,
                          include_distractors=False):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new label output: " + str(output))
    if not splits or len(set(splits)) != len(splits) or not set(splits).issubset(SPLITS):
        raise ValueError("Choose distinct train, validation or test splits")
    if method not in METHODS or phase not in PHASES or not np.isfinite(min_distance_mm) or min_distance_mm < 0:
        raise ValueError("Invalid method, phase or minimum distance")
    plan, models, run = _inputs(Path(work_dir), Path(model_dir) if model_dir else None)
    limit = run["xyz_limit"] if xyz_limit is None else xyz_limit
    if not 0 < limit <= 1:
        raise ValueError("xyz-limit must lie in (0, 1]")
    if preference_fingerprint(preferences_dir) != run["preferences_fingerprint"]:
        raise ValueError("Preferences differ from the calibration plan")
    settings = dict(phase=phase, min_distance_mm=min_distance_mm, xyz_limit=limit)
    if include_distractors:
        settings["include_distractors"] = True
    matrix = models[method]
    rows, verified, counts = [], {}, {}
    for split in splits:
        index = PairIndex(preferences_dir, split)
        if not index.matches:
            raise ValueError("No paired matches in " + split)
        skipped = Counter()
        with_distractors = 0
        for match, actions, direction, reason, distractors in _label_split(index, plan, matrix, settings, verified):
            if reason:
                skipped[reason] += 1
                direction = np.zeros((calibration.HORIZON, len(run["axes"])))
            if distractors is not None and distractors[1].any():
                with_distractors += 1
            rows.append((match, actions, direction, reason, distractors))
        counts[split] = dict(matches=len(index.matches), windows=len(index.windows),
                             valid=len(index.matches) - sum(skipped.values()), skipped=dict(skipped))
        if include_distractors:
            counts[split]["with_valid_distractors"] = with_distractors
        print("{}: {}".format(split, counts[split]), flush=True)
    if preference_fingerprint(preferences_dir) != run["preferences_fingerprint"]:
        raise ValueError("Preference indices changed during label generation")
    for path, signature in verified.items():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != signature:
            raise ValueError("Source changed during label generation: " + str(path))
    metadata = dict(schema=SCHEMA, axes=run["axes"], horizon=calibration.HORIZON, method=method,
                    plan_id=run["plan_id"], model_sha256=run["model_sha256"],
                    preferences_fingerprint=run["preferences_fingerprint"], units="raw_command",
                    order="step_then_axis", splits=list(splits), settings=settings, counts=counts)
    rows.sort(key=lambda row: row[0]["match_id"])
    matches, actions, directions, reasons, distractors = zip(*rows)
    arrays = {key + "s": np.asarray([m[key] for m in matches], dtype=str)
              for key in ("match_id", "window_id", "split", "scoring_object_id")}
    arrays.update(actions=np.asarray(actions, np.float32), directions=np.asarray(directions, np.float32),
                  valid=np.asarray([not reason for reason in reasons]), skip_reasons=np.asarray(reasons, dtype=str),
                  metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)))
    if include_distractors:
        rivals, valid, ids = zip(*distractors)
        arrays.update(distractor_directions=np.asarray(rivals), distractor_valid=np.asarray(valid),
                      distractor_object_ids=np.asarray(ids, dtype=str))
    if not np.isfinite(arrays["actions"]).all():
        raise ValueError("Actions are not representable in the feature cache")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print("Saved: {}".format(output), flush=True)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="Existing Jacobian calibration directory")
    parser.add_argument("--model-dir", type=Path, help="Alternate fit directory if used during calibration")
    parser.add_argument("--preferences-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New label file (.npz)")
    parser.add_argument("--method", choices=METHODS, default="full")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "validation"])
    parser.add_argument("--phase", choices=PHASES, default="approach",
                        help="Mask near windows, select only near windows, or allow all before closure")
    parser.add_argument("--min-distance-mm", type=float, default=0.,
                        help="Mask goal distances at or below this value in the calibrated axes")
    parser.add_argument("--xyz-limit", type=float, help="Raw XYZ component bound, defaults to plan setting")
    parser.add_argument("--include-distractors", action="store_true",
                        help="Also project all other legal pick candidates for relative gradient supervision")
    return build_gradient_labels(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
