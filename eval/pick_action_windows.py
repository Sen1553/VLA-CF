"""Read query-aligned, executed action windows without a model or simulator.

These are UNLABELED candidates, not automatically positive/negative examples.
python eval/pick_action_windows.py --args.hdf5_path datasets/picks.hdf5
"""

from collections import Counter
import dataclasses
import json
from pathlib import Path
from typing import Optional

import h5py
import numpy as np


@dataclasses.dataclass
class Args:
    hdf5_path: Path
    window_length: int = 5

    # Optional JSONL index only; images/actions remain in the source HDF5.
    output_path: Optional[Path] = None


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _eligible(group):
    return (group.attrs.get("status") == "complete"
            and group.attrs.get("end_reason") == "pick_complete"
            and bool(group.attrs.get("pick_valid", False))
            and bool(group.attrs.get("actual_picked_object_id", "")))


def _validate_episode(group):
    n = int(group.attrs["num_samples"])
    observations = int(group.attrs["num_observations"])
    if n < 0 or observations != n + 1:
        raise ValueError("{}: expected T actions and T+1 observations".format(group.name))
    for name, count, tail in (("actions", n, (7,)), ("state", observations, (8,)),
                              ("policy_query_id", n, ()), ("policy_query_step", n, ())):
        dataset = group[name]
        if dataset.shape[1:] != tail or len(dataset) < count:
            raise ValueError("{}: {} shape/committed length mismatch".format(group.name, name))
    for name in ("image", "wrist_image"):
        dataset = group[name]
        if dataset.ndim != 4 or dataset.shape[-1] != 3 or len(dataset) < observations:
            raise ValueError("{}: {} shape/committed length mismatch".format(group.name, name))
    if not group.attrs.get("split_group_id"):
        raise ValueError("{}: missing split_group_id".format(group.name))
    return n


def _query_window(group, query_id, window_length, committed_actions):
    query = group["policy_queries/query_{:06d}".format(query_id)]
    if int(query.attrs["executed_steps"]) != window_length:
        raise ValueError("{}: executed_steps must equal window_length".format(query.name))
    start = int(query.attrs["observation_index"])
    end = start + window_length
    proposal = query["actions"]
    if start < 0 or end > committed_actions:
        raise ValueError("{}: window exceeds committed actions".format(query.name))
    if proposal.ndim != 2 or proposal.shape[1] != 7 or len(proposal) < window_length:
        raise ValueError("{}: invalid proposal shape".format(query.name))
    if (not np.all(group["policy_query_id"][start:end] == query_id)
            or not np.array_equal(group["policy_query_step"][start:end], np.arange(window_length))):
        raise ValueError("{}: action/query alignment mismatch".format(query.name))
    # Read the actual commands; never substitute the unexecuted proposal suffix.
    actions = group["actions"][start:end]
    if not np.isfinite(actions).all() or not np.array_equal(actions, proposal[:window_length]):
        raise ValueError("{}: executed actions differ from the recorded proposal prefix".format(query.name))
    return start, actions


def _validate_window_length(window_length):
    if isinstance(window_length, bool) or not isinstance(window_length, (int, np.integer)) or window_length < 1:
        raise ValueError("window_length must be a positive integer")


def build_window_index(hdf5_path, window_length=5):
    """Return JSON-serializable candidate records and counts, without loading images.

    Only complete valid-pick episodes and queries with exactly window_length
    executed steps are eligible. Trajectory outcome is provenance, NOT a window
    label. Split by split_group_id before labeling, pairing or sampling windows.
    """
    _validate_window_length(window_length)
    path = Path(hdf5_path).resolve()
    records, counts = [], Counter()
    with h5py.File(path, "r") as handle:
        if _text(handle.attrs.get("schema_version", "")) != "libero_cf_pick_v1":
            raise ValueError("Expected collect_pick_data.py schema libero_cf_pick_v1")
        for name in sorted(handle["data"], key=lambda value: int(value.rsplit("_", 1)[1])):
            group = handle["data"][name]
            counts["episodes_total"] += 1
            if not _eligible(group):
                counts["episodes_skipped"] += 1
                continue
            n = _validate_episode(group)
            counts["episodes_eligible"] += 1
            for query_name in sorted(group["policy_queries"]):
                query = group["policy_queries"][query_name]
                executed = int(query.attrs["executed_steps"])
                if executed != window_length:
                    counts["queries_skipped_length"] += 1
                    continue
                query_id = int(query_name.rsplit("_", 1)[1])
                start, _ = _query_window(group, query_id, window_length, n)
                records.append({
                    "source_file": str(path), "trajectory_id": name,
                    "policy_query_id": query_id, "window_start": start,
                    "window_length": window_length,
                    "scene_id": _text(group.attrs["scene_id"]),
                    "split_group_id": _text(group.attrs["split_group_id"]),
                    "collection_prompt": _text(group.attrs["collection_prompt"]),
                    "trajectory_picked_object_id": _text(group.attrs["actual_picked_object_id"]),
                    "first_pick_observation_index": int(group.attrs.get(
                        "first_pick_observation_index", group.attrs.get("pick_end_observation_index", -1))),
                    "episode_end_observation_index": int(group.attrs.get("episode_end_observation_index", n)),
                    "post_pick_steps": int(group.attrs.get("post_pick_steps", 0)),
                    "label_status": "unreviewed", "window_target_object": None,
                    "scoring_prompt": None, "match_label": None,
                })
    counts["candidate_windows"] = len(records)
    return records, dict(counts)


def load_window(group, policy_query_id, window_length=5):
    """Load Scorer inputs from an open demo group, using its query-start observation.

    Outputs retain recorded field names and values: no flip, action scaling,
    dtype conversion, future images or automatic prompt/label injection.
    The caller supplies a reviewed scoring_prompt and label separately.
    """
    _validate_window_length(window_length)
    if not _eligible(group):
        raise ValueError("{}: not a complete valid-pick episode".format(group.name))
    n = _validate_episode(group)
    start, actions = _query_window(group, policy_query_id, window_length, n)
    return {"image": group["image"][start],
            "wrist_image": group["wrist_image"][start],
            "state": group["state"][start],
            "actions": actions}


def pick_action_windows(args: Args):
    records, counts = build_window_index(args.hdf5_path, args.window_length)
    print("File: {}".format(args.hdf5_path))
    print(json.dumps(counts, ensure_ascii=False, sort_keys=True))
    print("Unlabeled candidates only; review attempts/phases before assigning match_label.")
    if args.output_path is not None:
        output = Path(args.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also protects the source file and existing labels.
        with output.open("x", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print("Index: {}".format(output))


if __name__ == "__main__":
    import tyro

    tyro.cli(pick_action_windows)
