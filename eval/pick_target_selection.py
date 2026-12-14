"""Find query pairs that start nearby and diverge towards different objects.

Simulator geometry is used only to build the index. No observation or action
is exchanged between trajectories, and no test labels calibrate thresholds.
"""

from collections import Counter, defaultdict
import dataclasses
from itertools import combinations
import math

import numpy as np


@dataclasses.dataclass
class SelectionConfig:
    enabled: bool = True
    max_start_distance: float = 0.025
    max_object_shift: float = 0.04
    max_orientation_degrees: float = 30.0
    max_gripper_distance: float = 0.01
    min_separation: float = 0.005
    noise_quantile: float = 0.90
    min_noise_pairs: int = 5
    fallback_separation: float = 0.01

    def validate(self):
        for name, value in dataclasses.asdict(self).items():
            if name != "enabled" and (not math.isfinite(value) or value <= 0):
                raise ValueError("selection.{} must be finite and positive".format(name))
        if self.noise_quantile > 1 or self.max_orientation_degrees > 180:
            raise ValueError("Invalid selection quantile or orientation angle")
        if type(self.min_noise_pairs) is not int:
            raise ValueError("min_noise_pairs must be an integer")


def _identity(row):
    return row["source_id"], row["trajectory_id"]


def _direction(motion, a, b):
    axis = motion["objects"][a][:2] - motion["objects"][b][:2]
    length = np.linalg.norm(axis)
    return axis / length if length > 1e-6 else None


def _axis(left, right, a, b):
    u, v = _direction(left, a, b), _direction(right, a, b)
    if u is None or v is None or np.dot(u, v) < 0.9:
        return None
    return (u + v) / np.linalg.norm(u + v)


def _calibrate(buckets, motions, active, config):
    """Train-only null distribution of projected differences within repeats."""
    samples = defaultdict(list)
    for (scene, split, start), rows in buckets.items():
        if split != "train":
            continue
        groups = defaultdict(list)
        for row in rows:
            groups[row["split_group_id"], row["trajectory_picked_object_id"]].append(row)
        for (_, a), group in groups.items():
            for left, right in combinations(group, 2):
                x, y = motions[left["window_id"]], motions[right["window_id"]]
                for b in sorted(active[scene] - {a}):
                    u = _axis(x, y, a, b)
                    if u is not None:
                        key = scene, start, tuple(sorted((a, b)))
                        samples[key].append(abs(float((x["delta"][:2] - y["delta"][:2]) @ u)))
    return samples


def _compare(x, y, a, b, threshold, config):
    """A positive separation means the A rollout moves more towards A than B's."""
    start = float(np.linalg.norm(x["start"] - y["start"]))
    if start > config.max_start_distance:
        return None
    shift = max(float(np.linalg.norm(x["objects"][k] - y["objects"][k])) for k in (a, b))
    if shift > config.max_object_shift or np.linalg.norm(x["grip"] - y["grip"]) > config.max_gripper_distance:
        return None
    lengths = np.linalg.norm(x["quat"]) * np.linalg.norm(y["quat"])
    cos_limit = math.cos(math.radians(config.max_orientation_degrees) / 2)
    if lengths < 1e-8 or abs(x["quat"] @ y["quat"]) / lengths < cos_limit:
        return None
    u = _axis(x, y, a, b)
    if u is None:
        return None
    separation = float((x["delta"][:2] - y["delta"][:2]) @ u)
    command = float((x["command"] - y["command"]) @ u)
    # Match the travel distance in the table plane. A difference in descent
    # speed alone must not turn a common horizontal reach into a fork.
    nx, ny = np.linalg.norm(x["delta"][:2]), np.linalg.norm(y["delta"][:2])
    if min(nx, ny) <= 1e-8:
        return None
    matched = float(((x["delta"][:2] / nx - y["delta"][:2] / ny) @ u) * min(nx, ny))
    if separation <= threshold or matched < config.min_separation or command <= 0:
        return None

    # A faster version of the common reach can have large projected displacement
    # while both goals get equally close. Also require a change in relative progress.
    def gain(m, goal):
        offset = m["objects"][goal][:2] - m["start"][:2]
        return np.linalg.norm(offset) - np.linalg.norm(offset - m["delta"][:2])

    contrast = float(gain(x, a) - gain(x, b) + gain(y, b) - gain(y, a))
    # Future motion can veto a transient fork, never rescue an ambiguous action.
    future = float((x["future"][:2] - y["future"][:2]) @ u)
    if future < 0.75 * separation or contrast < config.min_separation:
        return None
    return {"start_distance": start, "layout_shift": shift, "xy_separation": separation,
            "relative_progress_gap": contrast, "equal_length_separation": matched, "command_separation": command,
            "next_xy_separation": future, "threshold": threshold}


def _promote(row, other, metrics, motion):
    if row["phase"] != "target_selection":
        row["previous_phase"] = row["phase"]
        row["previous_abstain_reason"] = row["abstain_reason"]
        row["previous_attempt_start"] = row.get("attempt_start", -1)
        row["attempt_start"] = motion["attempt"]
        row.update(label_status="auto_labeled", phase="target_selection", abstain_reason="",
                   label_weight=1.0, label_confidence="paired_motion",
                   window_target_object=row["trajectory_picked_object_id"], selection_links=[])
        row.setdefault("evidence", {}).update(target_progress=motion["progress"],
                                              next_target_progress=motion["continuation"])
    row["selection_links"].append(dict(metrics, window_id=other["window_id"],
                                       other_object=other["trajectory_picked_object_id"]))


def select_target_windows(rows, motions, config, *, min_progress, min_train_trajectories,
                          window_limit, max_cross_negatives):
    """Promote both endpoints together, respecting both per-trajectory budgets."""
    config.validate()
    support = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row["split"] == "train" and row["label_status"] == "auto_labeled":
            support[row["scene_id"]][row["window_target_object"]].add(_identity(row))
    active = {scene: {k for k, v in groups.items() if len(v) >= min_train_trajectories}
              for scene, groups in support.items()}
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda w: w["window_id"]):
        motion = motions.get(row["window_id"])
        if not motion or not motion["early"] or row["phase"] not in ("unknown", "approach"):
            continue
        if row["label_status"] == "abstained":
            row["phase"] = "common_prefix"
        if row["trajectory_picked_object_id"] in active.get(row["scene_id"], set()):
            buckets[row["scene_id"], row["split"], row["window_start"]].append(row)
    noise = _calibrate(buckets, motions, active, config)
    thresholds, edges = {}, []
    for (scene, split, start), pool in sorted(buckets.items()):
        candidates = [row for row in pool if motions[row["window_id"]]["progress"] >= min_progress
                      and motions[row["window_id"]]["continuation"] >= 0]
        for left, right in combinations(candidates, 2):
            a, b = left["trajectory_picked_object_id"], right["trajectory_picked_object_id"]
            if a == b or _identity(left) == _identity(right):
                continue
            key = scene, start, tuple(sorted((a, b)))
            if key not in thresholds:
                values = noise[key]
                calibrated = len(values) >= config.min_noise_pairs
                cutoff = float(np.quantile(values, config.noise_quantile)) if calibrated else config.fallback_separation
                thresholds[key] = {"scene_id": scene, "window_start": start, "objects": list(key[2]),
                                   "train_repeat_pairs": len(values), "calibrated": calibrated,
                                   "threshold": max(config.min_separation, cutoff)}
            metrics = _compare(motions[left["window_id"]], motions[right["window_id"]],
                               a, b, thresholds[key]["threshold"], config)
            if metrics:
                same = left["split_group_id"] == right["split_group_id"]
                metrics["same_initial_state"] = same
                # Reserve capacity for matched resets before considering different layouts.
                rank = (not same, start, metrics["start_distance"] + metrics["layout_shift"],
                        -metrics["xy_separation"], left["window_id"], right["window_id"])
                edges.append((rank, left, right, metrics))
    chosen = defaultdict(set)
    counts, same_counts = Counter(), Counter()
    for _, left, right, metrics in sorted(edges, key=lambda item: item[0]):
        if any(len(row.get("selection_links", [])) >= max(1, max_cross_negatives)
               or (window_limit and len(chosen[_identity(row)]) >= window_limit
                   and row["window_id"] not in chosen[_identity(row)]) for row in (left, right)):
            continue
        for row, other in ((left, right), (right, left)):
            chosen[_identity(row)].add(row["window_id"])
            _promote(row, other, metrics, motions[row["window_id"]])
        counts[left["split"]] += 1
        if metrics["same_initial_state"]:
            same_counts[left["split"]] += 1
    return {"thresholds": [thresholds[k] for k in sorted(thresholds)], "candidate_links": len(edges),
            "links_by_split": dict(counts), "same_initial_links_by_split": dict(same_counts),
            "common_prefix_windows": sum(row["phase"] == "common_prefix" for row in rows),
            "recovered_windows": sum(row.get("previous_abstain_reason", "") != "" for row in rows)}
