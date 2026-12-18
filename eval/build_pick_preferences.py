"""Build auditable, weakly labeled pick preference indices from raw HDF5.

python eval/build_pick_preferences.py --args.hdf5_path datasets/picks.hdf5
No model, simulator, or image duplication; inputs are opened read-only.
"""

from collections import Counter, defaultdict
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Literal, Optional, Tuple

import h5py
import numpy as np

if __package__:
    from .pick_action_windows import build_window_index
    from .pick_instruction_catalog import candidate_ids, catalog_for_episode, scene_variant_id
    from .pick_preference_pairs import assign_splits, build_pairs
    from .pick_window_labels import (APPROACH_WEIGHT, LABEL_VERSION, LOOKAHEAD_WINDOWS, DirectionalConfig,
                                     LabelConfig, annotate_episode_with_audit, discard_shared_motion)
    from .pick_target_selection import SelectionConfig, select_target_windows
else:
    from pick_action_windows import build_window_index
    from pick_instruction_catalog import candidate_ids, catalog_for_episode, scene_variant_id
    from pick_preference_pairs import assign_splits, build_pairs
    from pick_window_labels import (APPROACH_WEIGHT, LABEL_VERSION, LOOKAHEAD_WINDOWS, DirectionalConfig,
                                    LabelConfig, annotate_episode_with_audit, discard_shared_motion)
    from pick_target_selection import SelectionConfig, select_target_windows


SCHEMA = "libero_cf_pick_preferences_v1"


@dataclasses.dataclass
class Args:
    hdf5_path: Path
    additional_hdf5_paths: Tuple[Path, ...] = ()
    output_dir: Optional[Path] = None
    window_length: int = 5
    train_fraction: float = 0.7
    validation_fraction: float = 0.1
    seed: int = 7
    # Train trajectory support for cross-trajectory comparisons only.
    min_train_trajectories: int = 2
    max_cross_negatives: int = 2

    # Default: retain all directed windows, or four per phase for legacy.
    max_windows_per_trajectory_phase: Optional[int] = None

    # Only the legacy mode uses these stage-specific settings.
    label: LabelConfig = dataclasses.field(default_factory=LabelConfig)
    selection: SelectionConfig = dataclasses.field(default_factory=SelectionConfig)

    # Use cosine and progress by default. Legacy reproduces the phased rules.
    label_mode: Literal["directional", "legacy"] = "directional"

    # Settings shared across tasks for the directional mode.
    directional: DirectionalConfig = dataclasses.field(default_factory=DirectionalConfig)


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _legacy_catalog(group):
    """Use explicit CF object metadata, never the stale BDDL obj_of_interest.

    Reproduce the original Object-only basket prompts for legacy comparisons.
    """
    spec = json.loads(_text(group.attrs["task_spec_json"]))
    catalog = {}
    for condition in spec["conditions"]:
        fields = condition.split()
        if len(fields) != 3 or fields[0] != "in" or fields[2] != "basket_1_contain_region":
            raise ValueError("{}: supported catalog is 'in <object> basket_1_contain_region'; "
                             "other relations need an explicit prompt renderer".format(group.name))
        name = fields[1]
        match = re.fullmatch(r"([a-z][a-z0-9_]*)_[0-9]+", name)
        if match is None or match.group(1) == "basket":
            raise ValueError("{}: unsupported target object {!r}".format(group.name, name))
        prompt = "pick up the {} and place it in the basket".format(match.group(1).replace("_", " "))
        if name in catalog or prompt in catalog.values():
            raise ValueError("{}: duplicate or linguistically ambiguous target".format(group.name))
        catalog[name] = prompt
    if not catalog:
        raise ValueError("{}: empty target catalog".format(group.name))
    return catalog


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _counts(rows, field):
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def build_pick_preferences(args: Args):
    if args.label_mode not in ("directional", "legacy"):
        raise ValueError("Expected directional or legacy label_mode")
    directional = args.label_mode == "directional"
    label_config = args.directional if directional else args.label
    label_config.validate()
    if not directional:
        args.selection.validate()
    use_selection = not directional and args.selection.enabled
    limit = args.max_windows_per_trajectory_phase
    if limit is None:
        limit = 0 if directional else 4
    if args.window_length < 1 or args.min_train_trajectories < 1 or args.max_cross_negatives < 0:
        raise ValueError("Invalid window length, class coverage threshold or negative count")
    if limit < 0:
        raise ValueError("max_windows_per_trajectory_phase must be nonnegative")
    assign_splits([], args.train_fraction, args.validation_fraction, args.seed)
    paths = [Path(path).resolve() for path in (args.hdf5_path,) + tuple(args.additional_hdf5_paths)]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate input path")
    output = (Path(args.output_dir).resolve() if args.output_dir is not None
              else paths[0].with_name(paths[0].stem + "_preferences"))
    if output.exists():
        raise FileExistsError("Output directory already exists; choose a new directory: {}".format(output))

    sources, episodes, candidates_by_source, catalogs, signatures = [], [], {}, {}, {}
    competitors, overrides = {}, {}
    seen_digests = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        signatures[str(path)] = (stat.st_size, stat.st_mtime_ns)
        digest = _sha256(path)
        if digest in seen_digests:
            raise ValueError("Duplicate HDF5 content would duplicate training samples: {}".format(path))
        seen_digests.add(digest)
        source_id = "source_" + digest[:16]
        print("Reading {}".format(path), flush=True)
        candidates, window_counts = build_window_index(path, args.window_length)
        grouped = defaultdict(list)
        for candidate in candidates:
            row = dict(candidate)
            row.pop("source_file", None)
            row.update(source_id=source_id,
                       window_id="{}:{}:q{}".format(source_id, row["trajectory_id"], row["policy_query_id"]))
            grouped[row["trajectory_id"]].append(row)
        candidates_by_source[source_id] = grouped
        try:
            source_path = Path(os.path.relpath(path, output)).as_posix()
        except ValueError:  # Windows sources and output may be on different drives.
            source_path = str(path)
        with h5py.File(path, "r") as handle:
            if _text(handle.attrs.get("run_status", "")) not in (
                    "complete", "complete_with_errors", "interrupted_or_error"):
                raise ValueError("Source must not be actively collecting: {}".format(path))
            sources.append({"source_id": source_id, "path": source_path, "sha256": digest,
                            "size_bytes": stat.st_size, "window_counts": window_counts,
                            "detector_version": _text(handle.attrs.get("detector_version", "unrecorded")),
                            "collection_stop_mode": _text(handle.attrs.get("collection_stop_mode", "unrecorded"))})
            for name in sorted(handle["data"], key=lambda value: int(value.rsplit("_", 1)[1])):
                group = handle["data"][name]
                scene = _text(group.attrs["scene_id"])
                variant = scene_variant_id(group) if directional else scene
                if directional:
                    ids = sorted(candidate_ids(group))
                    if competitors.setdefault(variant, ids) != ids:
                        raise ValueError("Conflicting pick candidates for scene {}".format(variant))
                    catalog = catalog_for_episode(group, include_override=False)
                    if _text(group.attrs.get("requested_object_id", "")) not in catalog:
                        # Wait for the split before accepting a collection-only alias.
                        extra = catalog_for_episode(group)
                        overrides[source_id, name] = {k: v for k, v in extra.items() if k not in catalog}
                else:
                    catalog = _legacy_catalog(group)
                if catalogs.setdefault(variant, catalog) != catalog:
                    raise ValueError("Conflicting task descriptions for scene {}".format(variant))
                eligible = (group.attrs.get("status") == "complete"
                            and group.attrs.get("end_reason") == "pick_complete"
                            and bool(group.attrs.get("pick_valid", False))
                            and bool(group.attrs.get("actual_picked_object_id", "")))
                episodes.append({
                    "source_id": source_id, "trajectory_id": name, "scene_id": scene,
                    "split_group_id": _text(group.attrs["split_group_id"]),
                    "init_state_id": int(group.attrs["init_state_id"]),
                    "repeat_id": int(group.attrs["repeat_id"]),
                    "status": _text(group.attrs.get("status", "unknown")),
                    "end_reason": _text(group.attrs.get("end_reason", "unknown")),
                    "actual_picked_object_id": _text(group.attrs.get("actual_picked_object_id", "")),
                    "eligible": eligible, "candidate_windows": len(grouped[name]),
                    "exclusion_reason": None, "other_grasps": [],
                })
                if directional:
                    episodes[-1]["scene_variant_id"] = variant
                    episodes[-1]["task_key"] = _text(group.attrs.get("task_key", scene))

    splits = assign_splits(episodes, args.train_fraction, args.validation_fraction, args.seed)
    episode_index = {}
    for row in episodes:
        row["split"] = splits[row["split_group_id"]]
        episode_index[row["source_id"], row["trajectory_id"]] = row
        if directional and row["split"] == "train" and row["eligible"]:
            catalog = catalogs[row["scene_variant_id"]]
            for obj, prompt in overrides.get((row["source_id"], row["trajectory_id"]), {}).items():
                catalog[obj] = min(prompt, catalog.get(obj, prompt))
    annotations = []
    use_approach = directional and args.directional.version == "v2"
    motions = {} if use_selection or use_approach else None
    for path, source in zip(paths, sources):
        with h5py.File(path, "r") as handle:
            for name, candidates in candidates_by_source[source["source_id"]].items():
                episode = episode_index[source["source_id"], name]
                if not episode["eligible"]:
                    continue
                group = handle["data/" + name]
                variant = episode.get("scene_variant_id", episode["scene_id"])
                labeled, audit = annotate_episode_with_audit(
                    group, candidates, catalogs[variant], label_config, motion_by_id=motions,
                    candidate_objects=competitors.get(variant))
                episode.update(audit)
                if audit["exclusion_reason"]:
                    episode["eligible"] = False
                for row in labeled:
                    row["split"] = episode["split"]
                    if directional:
                        row["scene_variant_id"] = variant
                        row["task_key"] = episode["task_key"]
                    row["selected_for_training"] = False
                annotations.extend(labeled)
    annotations.sort(key=lambda row: row["window_id"])

    if use_approach:
        discard_shared_motion(annotations, motions, args.directional.margin_m)
        # Directional pairing uses only times and reset IDs, never simulator evidence.
        motions = None
    selection_report = None
    if use_selection:
        selection_report = select_target_windows(
            annotations, motions, args.selection, min_progress=args.label.min_approach_progress,
            min_train_trajectories=args.min_train_trajectories,
            window_limit=limit, max_cross_negatives=args.max_cross_negatives)
    buckets = defaultdict(list)
    for row in annotations:
        if row["label_status"] == "auto_labeled":
            buckets[(row["source_id"], row["trajectory_id"], row["phase"])].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: row["window_start"])
        selected = (np.linspace(0, len(bucket) - 1, limit, dtype=int).tolist()
                    if limit and len(bucket) > limit else range(len(bucket)))
        for index in selected:
            bucket[index]["selected_for_training"] = True
    selected = [row for row in annotations if row["selected_for_training"]]
    matches, pairs, pair_report = build_pairs(selected, catalogs, args.min_train_trajectories,
                                             args.max_cross_negatives, args.seed, motions=motions)
    for row in episodes:
        row.update(auto_labeled_windows=0, selected_windows=0)
    for window in annotations:
        episode = episode_index[window["source_id"], window["trajectory_id"]]
        episode["auto_labeled_windows"] += int(window["label_status"] == "auto_labeled")
        episode["selected_windows"] += int(window["selected_for_training"])
    groups_per_split = Counter(splits.values())
    report = {
        "label_mode": args.label_mode,
        "episodes": len(episodes), "eligible_episodes": sum(row["eligible"] for row in episodes),
        "groups_per_split": {split: groups_per_split[split] for split in ("train", "validation", "test")},
        "episodes_per_split": _counts(episodes, "split"),
        "episode_end_reasons": _counts(episodes, "end_reason"),
        "episode_exclusions": _counts([row for row in episodes if row["exclusion_reason"]], "exclusion_reason"),
        "candidate_windows": len(annotations),
        "auto_labeled_windows": sum(row["label_status"] == "auto_labeled" for row in annotations),
        "selected_windows": len(selected),
        "abstention_reasons": _counts([row for row in annotations if row["label_status"] == "abstained"], "abstain_reason"),
        "selected_phases": _counts(selected, "phase"),
        "target_selection": selection_report,
        "pairing": pair_report,
        "warnings": list(pair_report.get("warnings", [])),
    }
    if use_approach:
        labeled = [row for row in annotations if row["label_status"] == "auto_labeled"]
        report["supervision"] = {
            "labeled": _counts(labeled, "label_confidence"),
            "selected": _counts(selected, "label_confidence"),
            "earlier_attempts": sum(row["earlier_attempt"] for row in labeled),
            "by_split": {split: _counts([r for r in selected if r["split"] == split], "label_confidence")
                         for split in ("train", "validation", "test")},
            "by_object": {obj: _counts([r for r in selected if r["window_target_object"] == obj], "label_confidence")
                          for obj in sorted({r["window_target_object"] for r in selected})},
        }
    if not selected:
        report["warnings"].append("No rule-supported windows; inspect abstentions before adjusting global rules.")
    elif not directional and not any(row["phase"] in ("target_selection", "approach", "pregrasp") for row in selected):
        report["warnings"].append("Only grasp windows survived; target-choice guidance is not established by these labels.")
    for split in ("train", "validation", "test"):
        if not groups_per_split[split]:
            report["warnings"].append("No initial-state groups in {}".format(split))
        elif selection_report is not None and not selection_report["links_by_split"].get(split):
            report["warnings"].append("No paired target-selection windows in {}.".format(split))
    for path in paths:
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != signatures[str(path)]:
            raise ValueError("Input changed during processing: {}".format(path))

    config = dataclasses.asdict(args)
    config["max_windows_per_trajectory_phase"] = limit
    if directional:
        del config["label"], config["selection"]
    else:
        del config["directional"]
    config["hdf5_path"] = sources[0]["path"]
    config["additional_hdf5_paths"] = [source["path"] for source in sources[1:]]
    config["output_dir"] = "."
    manifest = {
        "schema": SCHEMA, "run_status": "complete",
        "label_version": args.directional.label_version if directional else LABEL_VERSION,
        "sources": sources, "config": config, "catalogs": catalogs,
        "active_objects": pair_report["active_objects"],
        "swap_candidates": pair_report["swap_candidates"],
        "files": {name: name + ".jsonl" for name in ("episodes", "windows", "matches", "pairs")},
        "report": "report.json",
        "label_semantics": "Weak labels for pick target compatibility; not place success or a calibrated Q value.",
        "pair_types": ["instruction_swap", "cross_trajectory"],
    }
    if use_selection:
        manifest["phase_sampling_weights"] = {"target_selection": 0.45, "approach": 0.35,
                                              "pregrasp": 0.15, "grasp": 0.05}
    if directional:
        manifest["candidate_objects"] = competitors
    if use_approach:
        manifest["approach"] = {"future_steps": LOOKAHEAD_WINDOWS * args.window_length,
                                "weak_weight": APPROACH_WEIGHT, "strong_weight": 1.0}
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("episodes", episodes), ("windows", annotations), ("matches", matches), ("pairs", pairs)):
        _write_jsonl(output / (name + ".jsonl"), rows)
    _write_json(output / "report.json", report)
    # Write the completed manifest last. A partially written directory is not loadable.
    _write_json(output / "manifest.json", manifest)
    print("Output: {}".format(output))
    print("Window labels: {}".format(manifest["label_version"]))
    print("Episodes: {}; eligible: {}; groups: {}".format(
        report["episodes"], report["eligible_episodes"], report["groups_per_split"]))
    print("Episode exclusions after valid pick: {}".format(report["episode_exclusions"]))
    print("Windows: {} candidates, {} auto-labeled, {} selected".format(
        len(annotations), report["auto_labeled_windows"], len(selected)))
    print("Matches: {}; pairs: {} ({})".format(len(matches), len(pairs), _counts(pairs, "pair_type")))
    print("Selected phases: {}".format(report["selected_phases"]))
    if directional:
        if use_approach:
            print("Selected supervision: {}".format(report["supervision"]["selected"]))
        print("Abstentions: {}".format(report["abstention_reasons"]))
        for split, counts in pair_report["split_counts"].items():
            print("{}: instruction_swap={}, cross_trajectory={}".format(
                split, counts["instruction_swap_pairs"], counts["cross_trajectory_pairs"]))
    if selection_report is not None:
        print("Target-selection links: {}; recovered windows: {}".format(
            selection_report["links_by_split"], selection_report["recovered_windows"]))
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    return report


if __name__ == "__main__":
    import tyro

    tyro.cli(build_pick_preferences)
