"""Conservative, abstaining pick-window labels from recorded simulator evidence.

Rules propose weak labels, not ground-truth intentions. No model or simulator
is loaded. Oracle evidence belongs in annotations, never in Scorer inputs.
"""

from collections import defaultdict
import dataclasses
from itertools import combinations
import json
from typing import Literal

import numpy as np

if __package__:
    from .collect_pick_data import _rotation_from_xyzw
else:
    from collect_pick_data import _rotation_from_xyzw


LABEL_VERSION = "pick_event_and_motion_v3"
DIRECTIONAL_V1 = "cosine_relative_progress_v1"
DIRECTIONAL_VERSION = "directional_approach_v2"
APPROACH_WEIGHT = 0.5
LOOKAHEAD_WINDOWS = 2


@dataclasses.dataclass
class DirectionalConfig:
    # One tolerance, in metres, shared by progress and both advantages.
    margin_m: float = 0.002
    # v1 reproduces the original single-window, last-attempt filter.
    version: Literal["v2", "v1"] = "v2"

    @property
    def label_version(self):
        return DIRECTIONAL_VERSION if self.version == "v2" else DIRECTIONAL_V1

    def validate(self):
        if not np.isfinite(self.margin_m) or self.margin_m <= 0:
            raise ValueError("directional margin_m must be finite and positive")
        if self.version not in ("v1", "v2"):
            raise ValueError("directional version must be v1 or v2")


def _directional_evidence(start, end, centers, names, target, margin):
    """Compare the actual XYZ displacement to every pickable instance.

    Freeze object centers at query start. Project the cosine lead onto the
    travel length so both leads have units of metres, with no mixing weights.
    """
    delta = end - start
    travel = float(np.linalg.norm(delta))
    offsets = centers - start
    initial = np.linalg.norm(offsets, axis=1)
    evidence = {"travel_m": travel}
    if travel < margin:
        return evidence, "insufficient_motion"
    if np.any(initial <= 1e-9):
        return evidence, "undefined_object_direction"

    cosines = np.clip((offsets @ delta) / (initial * travel), -1., 1.)
    progress = initial - np.linalg.norm(centers - end, axis=1)
    i = names.index(target)
    rivals = [j for j in range(len(names)) if j != i]
    angle_rival = max(rivals, key=cosines.__getitem__)
    progress_rival = max(rivals, key=progress.__getitem__)
    cosine_gap = float(cosines[i] - cosines[angle_rival])
    progress_gap = float(progress[i] - progress[progress_rival])
    evidence.update(
        target_cosine=float(cosines[i]), cosine_rival=names[angle_rival],
        cosine_margin=cosine_gap, projected_margin_m=travel * cosine_gap,
        target_progress=float(progress[i]), progress_rival=names[progress_rival],
        relative_progress_m=progress_gap,
    )
    if progress[i] < margin:
        return evidence, "insufficient_target_progress"
    if cosine_gap <= 0 or progress_gap <= 0:
        return evidence, "local_target_not_confirmed"
    if travel * cosine_gap < margin or progress_gap < margin:
        return evidence, "ambiguous_motion"
    return evidence, ""


def _approach_trend(t, h, eef, positions, blocked, first, names, target, margin, evidence):
    """Test a turn already visible in this query. The next two windows can only confirm it.

    All comparisons use object centers at t. This function only adds diagnostic
    evidence to the index. The action slice and its observation remain unchanged.
    """
    end = t + h
    after = end + LOOKAHEAD_WINDOWS * h
    if t < h or blocked[t - h:t + 1].any():
        return "no_previous_motion"
    if after >= first or blocked[t:after + 1].any():
        return "insufficient_future"
    centers = positions[t]
    target_id = names.index(target)
    trend = evidence["approach"]
    # Do not infer a turn towards the final target if this action is already
    # unambiguously directed towards a different object.
    strongest = evidence["cosine_rival"]
    _, other_reason = _directional_evidence(eef[t], eef[end], centers, names, strongest, margin)
    if not other_reason:
        return "different_target"

    prev = eef[t] - eef[t - h]
    delta = eef[end] - eef[t]
    prev_norm = np.linalg.norm(prev)
    if prev_norm < margin:
        return "no_previous_motion"
    # Compare both headings at the current pose and at equal speed. A faster
    # straight reach alone supplies no evidence of changing target preference.
    travel = evidence["travel_m"]
    change = min(prev_norm, travel) * (delta / travel - prev / prev_norm)
    offsets = centers - eef[t]
    directions = offsets / np.linalg.norm(offsets, axis=1, keepdims=True)
    rivals = {names.index(evidence[k]) for k in ("cosine_rival", "progress_rival")}
    turn = min(float(change @ (directions[target_id] - directions[j])) for j in rivals)
    trend["turn_m"] = turn
    if turn < margin:
        return "no_direction_change"

    trend["future_steps"] = after - end
    if np.any(np.linalg.norm(positions[t:after + 1] - centers, axis=-1) > margin):
        return "moving_object"
    future, why = _directional_evidence(eef[end], eef[after], centers, names, target, margin)
    for key, dest in (("target_progress", "future_progress_m"),
                      ("projected_margin_m", "future_projected_margin_m"),
                      ("relative_progress_m", "future_relative_progress_m")):
        if key in future:
            trend[dest] = future[key]
    distance = np.linalg.norm(eef[t:after + 1] - centers[target_id], axis=1)
    gains = -np.diff(distance[::h])
    trend["step_group_progress_m"] = gains.tolist()
    if np.any(gains < margin) or np.any(np.diff(distance) > margin):
        return "interrupted_progress"
    return "future_not_confirmed" if why else ""


def _retry_target(ee, centers, names, margin):
    """A failed close is usable only near one uniquely identifiable object."""
    distances = np.linalg.norm(centers - ee, axis=1)
    i, j = np.argsort(distances)[:2]
    separation = np.linalg.norm(centers - centers[i], axis=1)
    # Half the nearest-neighbor spacing is a layout-relative catchment radius.
    radius = float(np.partition(separation, 1)[1]) / 2
    if distances[j] - distances[i] < margin or distances[i] > radius:
        return None
    return names[i]


def discard_shared_motion(rows, motions, margin):
    """Veto indistinguishable first reaches in repeats with different outcomes.

    Only use already aligned examples within one split and one exact reset.
    A repeat is optional and can never promote a window or supply its action.
    """
    buckets = defaultdict(list)
    for row in rows:
        if row["window_id"] in motions:
            key = (row["scene_variant_id"], row["split"], row["split_group_id"], row["window_start"])
            buckets[key].append(row)
    for group in buckets.values():
        for a, b in combinations(group, 2):
            if a["trajectory_picked_object_id"] == b["trajectory_picked_object_id"]:
                continue
            x, u = motions[a["window_id"]]
            y, v = motions[b["window_id"]]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            length = min(nu, nv)
            if length < margin or np.linalg.norm(x - y) > length:
                continue
            if length * np.linalg.norm(u / nu - v / nv) > margin:
                continue
            for row, other in ((a, b), (b, a)):
                if row["label_status"] == "auto_labeled":
                    row["evidence"]["shared_with"] = other["window_id"]
                    row.update(label_status="abstained", phase="unknown", window_target_object=None,
                               label_confidence="unverified", label_weight=0.0, abstain_reason="shared_motion")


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


def annotate_episode_with_audit(group, candidates, catalog, config=None, *, motion_by_id=None,
                                candidate_objects=None):
    """Return annotated windows and an episode-level exclusion record.

    This deliberately leaves ambiguous/common-prefix windows unused. The final
    recorded object is only an anchor; it is never copied blindly to all queries.
    New query-completion tails and old immediately-truncated files are supported.
    """
    config = config or LabelConfig()
    config.validate()
    directional = isinstance(config, DirectionalConfig)
    rows = [dict(row, label_status="abstained", abstain_reason="", phase="unknown",
                 window_target_object=None, label_weight=0.0,
                 label_source=config.label_version if directional else LABEL_VERSION,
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
    if lift[first, obj] < lift_threshold:
        return reject_all("first_pick_geometry_not_supported")

    if directional:
        # Unknown-language objects still compete geometrically. A receptacle
        # (basket or plate) is not a possible pick target.
        objects = sorted(catalog if candidate_objects is None else candidate_objects)
        if len(objects) < 2 or len(set(objects)) != len(objects) or target not in objects or not set(objects) <= set(names):
            raise ValueError("{}: expected distinct pick candidates in object_names".format(group.name))
        indices = [names.index(key) for key in objects]
        v2 = config.version == "v2"
        centers = positions[:, indices]
        if v2:
            centers = centers.astype(float, copy=False)
            eef = eef.astype(float, copy=False)
        blocked = closed | contact.any(axis=1)
        closes = np.flatnonzero(~closed[:first] & closed[1:first + 1]) + 1
        reopens = np.flatnonzero(closed[:first] & ~closed[1:first + 1]) + 1
        last_attempt = int(reopens[-1]) if reopens.size else 0
        retry_targets = {int(k): _retry_target(eef[k], centers[k], objects, config.margin_m)
                         for k in closes if v2 and k < last_attempt}
        for row in rows:
            t = int(row["window_start"])
            h = int(row["window_length"])
            end = t + h
            if t < 0 or end > n or end <= t:
                raise ValueError("{}: window outside committed actions".format(group.name))
            earlier = t < last_attempt
            attempt = last_attempt
            if v2:
                previous = reopens[reopens <= t]
                attempt = int(previous[-1]) if previous.size else 0
                row["earlier_attempt"] = earlier
                if earlier and not closed[t]:
                    close_at = next((k for k in retry_targets if k > t), None)
                    row.update(retry_close=close_at, retry_target=retry_targets.get(close_at))
            row.update(attempt_start=attempt, first_pick_observation_index=first,
                       post_pick_steps_in_window=max(0, end - first))
            weak = False
            if earlier and not v2:
                reason = "before_last_attempt"
            elif end >= first or contact[t:end + 1].any():
                reason = "grasp_or_pick_window"
            elif earlier and closed[t:end + 1].any():
                reason = "gripper_closed"
            elif earlier and row["retry_target"] != target:
                reason = "unconfirmed_retry"
            else:
                row["evidence"], reason = _directional_evidence(
                    eef[t], eef[end], centers[t], objects, target, config.margin_m)
                if v2 and motion_by_id is not None and not attempt and not blocked[t:end + 1].any():
                    motion_by_id[row["window_id"]] = (eef[t].copy(), eef[end] - eef[t])
                if v2 and reason in ("local_target_not_confirmed", "ambiguous_motion"):
                    trend = {"local_reason": reason, "future_steps": 0}
                    row["evidence"]["approach"] = trend
                    trend["reason"] = _approach_trend(
                        t, h, eef, centers, blocked, first, objects, target, config.margin_m, row["evidence"])
                    if not trend["reason"]:
                        reason = ""
                        weak = True
            if reason:
                row["abstain_reason"] = reason
            else:
                row.update(label_status="auto_labeled", phase="directed_motion", window_target_object=target,
                           label_confidence="approach_trend" if weak else "cosine_and_relative_progress",
                           label_weight=APPROACH_WEIGHT if weak else 1.0)
        return rows, audit

    quats = _array(group, "obs/eef_quat", n + 1, (4,))
    if distances[first, obj] > config.max_target_distance:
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
