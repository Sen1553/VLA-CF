"""Conservative, abstaining pick-window labels from recorded simulator evidence.

Rules propose weak labels, not ground-truth intentions. No model or simulator
is loaded. Oracle evidence belongs in annotations, never in Scorer inputs.
"""

import dataclasses
import json

import numpy as np

if __package__:
    from .collect_pick_data import _rotation_from_xyzw
else:
    from collect_pick_data import _rotation_from_xyzw


LABEL_VERSION = "pick_event_and_motion_v3"


@dataclasses.dataclass
class LabelConfig:
    max_target_distance: float = 0.18
    nearest_margin: float = 0.015
    min_target_fraction: float = 0.8
    min_approach_progress: float = 0.005
    max_retreat_step: float = 0.015
    max_foreign_displacement: float = 0.02
    max_lookback_steps: int = 80
    pregrasp_distance: float = 0.10
    max_tail_relative_drift: float = 0.01

    def validate(self):
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError("{} must be finite and positive".format(field.name))
        if self.min_target_fraction > 1:
            raise ValueError("min_target_fraction must be <= 1")
        if not isinstance(self.max_lookback_steps, int):
            raise ValueError("max_lookback_steps must be an integer")


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _array(group, name, count, tail):
    data = group[name]
    if data.shape[1:] != tail or len(data) < count:
        raise ValueError("{}: invalid shape/committed length for {}".format(group.name, name))
    result = data[:count]
    if not np.isfinite(result).all():
        raise ValueError("{}: nonfinite evidence in {}".format(group.name, name))
    return result


def _other_grasps(group, names, target, contact, closed, lift, lift_threshold):
    """Return the first conflicting grasp evidence per object over the entire recording.

    An earlier attempt may drop the object before the stable-pick detector fires.
    Use the simulator's grasp check, not mere proximity or an empty close. Include
    the query tail and observations outside all retained five-step windows.
    """
    evidence = contact & (closed[:, None] | (lift >= lift_threshold))
    if "label_evidence/co_motion_valid" in group:
        following = _array(group, "label_evidence/co_motion_valid", len(contact), (len(names),)).astype(bool)
    else:
        following = np.zeros_like(contact)  # Legacy recordings have only contact evidence.
    conflicts = []
    for j, name in enumerate(names):
        if name == target:
            continue
        indices = np.flatnonzero(evidence[:, j] | following[:, j])
        if indices.size:
            t = int(indices[0])
            conflicts.append({"object_id": name, "observation_index": t,
                              "signal": "grasp_contact" if evidence[t, j] else "co_motion_valid"})
    return conflicts


def annotate_episode(group, candidates, catalog, config=None):
    """Return annotated windows, including abstentions for excluded trajectories."""
    return annotate_episode_with_audit(group, candidates, catalog, config)[0]


def annotate_episode_with_audit(group, candidates, catalog, config=None, *, motion_by_id=None):
    """Return annotated windows and an episode-level exclusion record.

    This deliberately leaves ambiguous/common-prefix windows unused. The final
    recorded object is only an anchor; it is never copied blindly to all queries.
    New query-completion tails and old immediately-truncated files are supported.
    """
    config = config or LabelConfig()
    config.validate()
    rows = [dict(row, label_status="abstained", abstain_reason="", phase="unknown",
                 window_target_object=None, label_weight=0.0, label_source=LABEL_VERSION,
                 label_confidence="unverified", attempt_start=-1,
                 scoring_prompt=None, match_label=None, post_pick_steps_in_window=0)
            for row in candidates]

    audit = {"exclusion_reason": None, "other_grasps": []}

    def reject_all(reason):
        audit["exclusion_reason"] = reason
        for row in rows:
            row["abstain_reason"] = reason
        return rows, audit

    n = int(group.attrs["num_samples"])
    first = int(group.attrs.get("first_pick_observation_index",
                                group.attrs.get("pick_end_observation_index", -1)))
    target = _text(group.attrs.get("actual_picked_object_id", ""))
    event_target = _text(group.attrs.get("first_picked_object_id", target))
    if first < 1 or first > n or event_target != target:
        return reject_all("invalid_first_pick_event")
    if target not in catalog:
        return reject_all("picked_object_outside_catalog")
    names = [_text(item) for item in group["object_names"][:]]
    if len(names) != len(set(names)) or target not in names or not set(catalog).issubset(names):
        raise ValueError("{}: object_names and task catalog disagree".format(group.name))
    obj = names.index(target)
    positions = _array(group, "label_evidence/object_positions", n + 1, (len(names), 3))
    contact = _array(group, "label_evidence/grasp_contact", n + 1, (len(names),)).astype(bool)
    eef = _array(group, "obs/ee_pos", n + 1, (3,))
    quats = _array(group, "obs/eef_quat", n + 1, (4,))
    actions = _array(group, "actions", n, (7,))
    distances = np.linalg.norm(positions - eef[:, None, :], axis=-1)
    lift = positions[:, :, 2] - positions[0, :, 2]
    if "label_evidence/lift_height" in group:
        lift = _array(group, "label_evidence/lift_height", n + 1, (len(names),))
    collection_config = json.loads(_text(group.file.attrs.get("config_json", "{}")))
    lift_threshold = float(collection_config.get("lift_height", 0.03))
    if not np.isfinite(lift_threshold) or lift_threshold <= 0:
        raise ValueError("Invalid collection lift_height")
    # Observation t follows actions[t - 1]. The initial frame has no command.
    closed = np.r_[False, actions[:, 6] > 0]
    audit["other_grasps"] = _other_grasps(group, names, target, contact, closed, lift, lift_threshold)
    if audit["other_grasps"]:
        return reject_all("multiple_grasp_targets")
    if lift[first, obj] < lift_threshold or distances[first, obj] > config.max_target_distance:
        return reject_all("first_pick_geometry_not_supported")

    others = [index for index in range(len(names)) if index != obj]
    rivals = [names.index(name) for name in catalog if name != target]
    nearest_other = np.min(distances[:, rivals], axis=1) if rivals else np.full(n + 1, np.inf)
    margin = nearest_other - distances[:, obj]
    foreign_contact = contact[:, others].any(axis=1) if others else np.zeros(n + 1, bool)

    if motion_by_id is not None:
        # This pass ignores nearest-object status and the 18 cm approach radius.
        # Keep the retry boundary even for the earlier choice of object.
        reopens = np.flatnonzero(closed[:first] & ~closed[1:first + 1]) + 1
        attempt = int(reopens[-1]) if reopens.size else 0
        grip = _array(group, "state", n + 1, (8,))[:, 6:]
        targets = {name: names.index(name) for name in catalog}

    # Stay in the most recent supported attempt. A reopen ends the preceding
    # attempt; the observation after that reopen may start the next one.
    start = first
    lower = max(0, first - config.max_lookback_steps)
    while start > lower:
        previous = start - 1
        if closed[previous] and not closed[start]:
            break
        if foreign_contact[previous]:
            break
        if distances[previous, obj] > config.max_target_distance:
            break
        if margin[previous] < 0 and not contact[previous, obj]:
            break
        if distances[start, obj] - distances[previous, obj] > config.max_retreat_step:
            break
        start -= 1

    for row in rows:
        t, end = int(row["window_start"]), int(row["window_start"] + row["window_length"])
        row.update(attempt_start=start, first_pick_observation_index=first,
                   post_pick_steps_in_window=max(0, end - first))
        if t < 0 or end > n or end <= t:
            raise ValueError("{}: window outside committed actions".format(group.name))
        if t >= first:
            row["abstain_reason"] = "starts_after_first_pick"
            continue
        if motion_by_id is not None:
            after = min(first, end + row["window_length"])
            current = positions[t, obj]
            distance = np.linalg.norm(eef[t:after + 1] - current, axis=1)
            h = end - t
            # No pre-contact relabeling of retries, contact, moving objects or
            # trajectories without a subsequent observation to verify the turn.
            early = (t >= attempt and end < first and distances[t, obj] > config.pregrasp_distance
                     and not closed[t:end + 1].any() and not contact[t:end + 1].any()
                     and not foreign_contact[t:after + 1].any()
                     and np.linalg.norm(positions[t:end + 1] - positions[t], axis=-1).max()
                     <= config.max_foreign_displacement
                     and np.diff(distance).max() <= config.max_retreat_step)
            motion_by_id[row["window_id"]] = {
                "start": eef[t], "quat": quats[t], "grip": grip[t], "closed": bool(closed[t]),
                "objects": {name: positions[t, j] for name, j in targets.items()},
                "early": early, "attempt": attempt, "delta": eef[end] - eef[t], "future": eef[after] - eef[t],
                "command": actions[t:end, :2].mean(axis=0),
                "progress": float(distance[0] - distance[h]) if early else None,
                "continuation": float(distance[h] - distance[-1]) if early else None,
            }
        if t < start:
            row["abstain_reason"] = "outside_last_supported_attempt"
            continue
        stop = min(end, first)
        sl = slice(t, stop + 1)
        supported = (margin[sl] >= config.nearest_margin) | contact[sl, obj]
        fraction = float(supported.mean())
        progress = float(distances[t, obj] - distances[stop, obj])
        target_contact = bool(contact[t + 1:stop + 1, obj].any())
        other_motion = (float(np.linalg.norm(positions[t:end + 1, others] - positions[t, others],
                                             axis=-1).max()) if others else 0.0)
        row["evidence"] = {
            "target_distance_start": float(distances[t, obj]),
            "target_distance_end": float(distances[stop, obj]),
            "target_progress": progress, "target_support_fraction": fraction,
            "target_contact": target_contact, "max_other_object_displacement": other_motion,
        }
        if foreign_contact[t:end + 1].any():
            reason = "other_object_contact"
        elif other_motion > config.max_foreign_displacement:
            reason = "other_object_motion"
        elif fraction < config.min_target_fraction:
            reason = "target_not_distinguishable"
        elif progress < config.min_approach_progress and not target_contact and end < first:
            reason = "insufficient_target_directed_motion"
        else:
            reason = ""
        if not reason and end > first:
            relative = np.asarray([(positions[k, obj] - eef[k]) @ _rotation_from_xyzw(quats[k])
                                   for k in range(first, end + 1)])
            drift = float(np.linalg.norm(relative - relative[0], axis=1).max())
            row["evidence"]["post_pick_relative_drift"] = drift
            if (not closed[first + 1:end + 1].all()
                    or (lift[first + 1:end + 1, obj] < lift_threshold).any()
                    or (distances[first + 1:end + 1, obj] > config.max_target_distance).any()
                    or drift > config.max_tail_relative_drift):
                reason = "unsupported_post_pick_tail"
        if reason:
            row["abstain_reason"] = reason
            continue
        grasp = target_contact or bool((lift[sl, obj] >= lift_threshold).any()) or end >= first
        phase = "grasp" if grasp else "pregrasp" if distances[t, obj] <= config.pregrasp_distance else "approach"
        row.update(label_status="auto_labeled", abstain_reason="", window_target_object=target,
                   phase=phase, label_weight=0.5 if grasp else 1.0, label_confidence="rule_supported")
    return rows, audit
