"""Deterministic CF19 train-only layout proposals for paired replay.

Use the same executed queries and approach mask as the XY gradient labels.
Candidate geometry only ranks proposals. Replay checks support, collisions and
the endpoint, and validate_layout rechecks the resulting language bindings.
"""

from collections import Counter, defaultdict
import csv
from itertools import combinations
import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from eval import pick_action_windows as windows
from eval import pick_instruction_catalog as language
from eval import pick_jacobian_replay as calibration
from pick_scorer.build_gradient_labels import _near_windows, _window


_BINS = 8
_XY_TOL = .005


def _pick_pool():
    with Path(__file__).with_name("cf19_split.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    pool = {r["task_key"]: r["source_scene"] for r in rows if r["role"] == "pick_pool"}
    resets = {r["init_sha256"] for r in rows if r["role"] == "pick_pool"}
    if len(pool) != 19 or any(r["role"] != "pick_pool" and (
            r["source_scene"] in pool.values() or r["init_sha256"] in resets) for r in rows):
        raise ValueError("Expected 19 CF19 pick_pool tasks disjoint from evaluation scenes")
    return pool


def _kind(name):
    return name.rsplit("_", 1)[0]


def _prompts(group, placements):
    # Rebuild *only* the current facts. Neither a recorded prompt override nor
    # the BDDL language/goal can establish what a moved bowl refers to.
    facts = " ".join("(on {} {})".format(obj, place) for obj, place in placements.items())
    scene = SimpleNamespace(attrs=dict(task_spec_json=group.attrs["task_spec_json"],
                                       bddl_file_content="(:init " + facts + ")"))
    return language.catalog_for_episode(scene, include_override=False)


def _stacks(ids, places):
    """Only linear, completely specified stacks on known external supports."""
    children = {p: obj for obj, p in places.items() if p in ids}
    if len(places) != len(set(places.values())):
        return []  # Multiple occupants of a slot or support.
    roots = sorted(k for k in ids if places[k] not in ids)
    stacks = []
    for root in roots:
        support = places[root]
        if not (support.startswith(("floor_", "main_table_"))
                or support in ("wooden_cabinet_1_top_side", "flat_stove_1_cook_region")):
            return []
        stack = [root]
        while stack[-1] in children:
            stack.append(children[stack[-1]])
        stacks.append(stack)
    return stacks if sum(map(len, stacks)) == len(ids) else []


def _swaps(group, names):
    """Enumerate swaps of unlike roots. Only the exposed tops are pickable."""
    _, ids, basket = language._read(group)
    if len(names) != len(set(names)) or set(names) != set(ids) | {"basket_1" if basket else "plate_1"}:
        raise ValueError("Task candidates and recorded object names disagree")
    places = {}
    for fact in language._layout(group)[1]:
        if len(fact) != 3 or fact[1] not in names:
            continue
        predicate, obj, place = fact
        if predicate != "on" or obj in places:
            return
        places[obj] = place
    if set(places) != set(names):
        return
    before = _prompts(group, places)
    for left, right in combinations(_stacks(ids, places), 2):
        a, b = left[0], right[0]
        if _kind(a) == _kind(b):
            continue
        moved = places.copy()
        moved[a], moved[b] = places[b], places[a]
        after = _prompts(group, moved)
        targets = [left[-1], right[-1]]
        # A location-dependent description must still identify the same
        # instance. A bowl on a box can follow the box; a bowl by an anchor
        # cannot take the anchor's slot and keep its old description.
        if all(k in before and before[k] == after.get(k) for k in targets):
            yield dict(groups=[left, right], targets=targets, prompts=[before[k] for k in targets])


def _supported(groups, xyz):
    for stack in groups:
        for parent, child in zip(stack, stack[1:]):
            delta = xyz[child] - xyz[parent]
            if np.linalg.norm(delta[:2]) > .075 or not 0 < delta[2] < .20:
                return False
    return True


def _translated(groups, xyz):
    # Only horizontal components enter proposal ranking. The simulator uses
    # actual support heights, including exchanges between furniture and table.
    left, right = groups
    offset = (xyz[right[0]] - xyz[left[0]])[:2]
    result = {k: v[:2].copy() for k, v in xyz.items()}
    for stack, delta in ((left, offset), (right, -offset)):
        for obj in stack:
            result[obj] += delta
    return result


def validate_layout(group, alternative, original_xyz, swapped_xyz):
    """Reject stale bindings even if the simulator accepted the contact graph."""
    names = [windows._text(v) for v in group["object_names"][:]]
    old, new = [{k: np.asarray(v, dtype=float) for k, v in positions.items()}
                for positions in (original_xyz, swapped_xyz)]
    for layout in (old, new):
        if (set(layout) != set(names) or any(v.shape != (3,) or not np.isfinite(v).all()
                                            for v in layout.values())):
            raise ValueError("Missing or invalid layout coordinates")
    if not any(all(alt[key] == alternative[key] for key in alt) for alt in _swaps(group, names)):
        raise ValueError("The two prompts must identify the same exposed instances after the swap")
    groups = alternative["groups"]
    predicted = _translated(groups, old)
    if (not _supported(groups, old) or not _supported(groups, new)
            or any(np.linalg.norm(predicted[k] - new[k][:2]) > _XY_TOL for k in names)
            or any(np.linalg.norm(new[k][:2] - old[k][:2]) < .03 for k in alternative["targets"])):
        raise ValueError("Actual positions disagree with the proposed supports or swapped slots")


def _bearing(position, endpoint):
    delta = position[:2] - endpoint[:2]
    if np.linalg.norm(delta) <= 1e-8:
        return None
    return math.degrees(math.atan2(delta[1], delta[0]))


def _bin(angle):
    return math.floor(angle * _BINS / 360 + .5) % _BINS


def _options(swaps, xyz, endpoint, min_angle_deg):
    for swap in swaps:
        groups, targets = swap["groups"], swap["targets"]
        if not _supported(groups, xyz):
            continue
        shifted = _translated(groups, xyz)
        if any(np.linalg.norm(shifted[k] - xyz[k][:2]) < .03 for k in targets):
            continue
        angles = [_bearing(layout[k], endpoint) for layout in (xyz, shifted) for k in targets]
        if None in angles:
            continue
        # Enforce both prompt separation in each scene and a direction
        # change for each individual prompt across the two observations.
        separation = min(abs((angles[i] - angles[j] + 180) % 360 - 180)
                         for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)))
        if separation >= min_angle_deg:
            yield dict(swap, min_angle_deg=separation, original_bins=list(map(_bin, angles[:2])),
                       swapped_bins=list(map(_bin, angles[2:])))


def _read_candidates(index, pool, min_angle_deg, hist, rejected):
    """Read each training query once. Never open an evaluation trajectory."""
    if (index.split != "train" or {w["task_key"] for w in index.windows.values()} != set(pool)
            or any(r["split"] != "train" for table in (index.pair_rows, index.matches.values(), index.windows.values())
                   for r in table)):
        raise ValueError("Layout planning requires the 19 CF19 pick_pool tasks and train split only")
    near = _near_windows(index)
    matches = defaultdict(set)
    for match in index.matches.values():
        matches[match["window_id"]].add(match["scoring_object_id"])
    sources = defaultdict(lambda: defaultdict(list))
    for w in index.windows.values():
        sources[w["source_id"]][w["trajectory_id"]].append(w)
    for sid, demos in sorted(sources.items()):
        calibration._verify_file(index, sid)
        with h5py.File(index.source_paths[sid], "r") as handle:
            if windows._text(handle.attrs["schema_version"]) != "libero_cf_pick_v1":
                raise ValueError("Invalid source schema: " + sid)
            for demo, queries in sorted(demos.items()):
                group = handle["data/" + demo]
                task = windows._text(group.attrs["task_key"])
                if (task not in pool or windows._text(group.attrs["scene_id"]) != pool[task]
                        or not windows._eligible(group) or any(w["task_key"] != task for w in queries)):
                    raise ValueError("Invalid CF19 training trajectory: " + demo)
                length = windows._validate_episode(group)
                names = [windows._text(v) for v in group["object_names"][:]]
                swaps = list(_swaps(group, names))
                positions = group["label_evidence/object_positions"][:length + 1]
                contacts = group["label_evidence/grasp_contact"][:length + 1]
                first = int(group.attrs.get("first_pick_observation_index",
                                            group.attrs.get("pick_end_observation_index", -1)))
                for w in queries:
                    wid, t = w["window_id"], w["window_start"]
                    _, xyz, endpoint, reason = _window(group, w, length, names, near[wid], "approach", 1.)
                    if reason:
                        rejected[task][reason] += 1
                        continue
                    for target in sorted(matches[wid]):
                        angle = _bearing(xyz[target], endpoint)
                        if angle is not None:
                            hist[target][_bin(angle)] += 1
                    end = t + calibration.HORIZON
                    if end >= first:
                        rejected[task]["not_before_first_pick"] += 1
                        continue
                    if (contacts[:t].any() or not np.isfinite(positions[:end + 1]).all()
                            or np.max(np.linalg.norm(positions[:end + 1] - positions[t], axis=-1)) > _XY_TOL):
                        rejected[task]["prior_contact_or_motion"] += 1
                        continue
                    options = list(_options(swaps, xyz, endpoint, min_angle_deg))
                    if not options:
                        rejected[task]["no_eligible_swap"] += 1
                        continue
                    row = {k: w[k] for k in ("window_id", "task_key", "source_id", "trajectory_id",
                                             "window_start", "split_group_id", "split")}
                    yield dict(row, alternatives=options)


def _sample(rows, hist, pilot, seed, inits_per_task, windows_per_trajectory, max_alternatives):
    # A pilot budget is shared across repeats at a given reset. A full run
    # budgets each recorded trajectory separately, including multiple repeats.
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        grouped[r["task_key"]][r["split_group_id"]].append(r)
    buckets = defaultdict(list)
    for task, groups in grouped.items():
        inits = sorted(groups, key=lambda k: calibration._digest([seed, task, k]))
        for init in inits[:inits_per_task]:
            for row in groups[init]:
                key = (task, init) if pilot else (row["source_id"], row["trajectory_id"])
                buckets[key].append(row)

    added = defaultdict(lambda: [0] * _BINS)

    def priority(option):
        counts = [hist[k][b] + added[k][b] for k, b in zip(option["targets"], option["swapped_bins"])]
        return -sum(1 / (1 + n) for n in counts), -option["min_angle_deg"]

    def rank(row):
        best = min(map(priority, row["alternatives"]))
        return best, calibration._digest([seed, row["window_id"]])

    # Give each reset/trajectory one turn before assigning second windows.
    # Only the first choice contributes to *proposed* coverage.
    selected = []
    order = sorted(buckets, key=lambda key: calibration._digest([seed, key]))
    for _ in range(windows_per_trajectory):
        for key in order:
            if not buckets[key]:
                continue
            row = min(buckets[key], key=rank)
            buckets[key].remove(row)
            row["alternatives"] = sorted(row["alternatives"], key=priority)[:max_alternatives]
            selected.append(row)
            choice = row["alternatives"][0]
            for target, bucket in zip(choice["targets"], choice["swapped_bins"]):
                added[target][bucket] += 1
    return selected, dict(added)


def plan_windows(index, *, pilot, seed, inits_per_task, windows_per_trajectory,
                 max_alternatives, min_angle_deg):
    """Return JSON-ready proposals and coverage counts before physical replay."""
    if (not (0 < min_angle_deg <= 180 and 1 <= windows_per_trajectory <= 2 and max_alternatives >= 1)
            or (pilot and (inits_per_task is None or not 1 <= inits_per_task <= 5))
            or (not pilot and inits_per_task is not None and inits_per_task < 1)):
        raise ValueError("Invalid window, initial state, alternative or angle budget")
    pool = _pick_pool()
    rejected = defaultdict(Counter)
    hist = defaultdict(lambda: [0] * _BINS)
    eligible = list(_read_candidates(index, pool, min_angle_deg, hist, rejected))
    rows, added = _sample(eligible, hist, pilot, seed, inits_per_task, windows_per_trajectory, max_alternatives)
    rows.sort(key=lambda r: (r["task_key"], r["source_id"], r["trajectory_id"], r["window_start"]))
    tasks = {}
    for task in sorted(pool):
        selected = [r for r in rows if r["task_key"] == task]
        tasks[task] = dict(eligible=sum(r["task_key"] == task for r in eligible), selected=len(selected),
                           initial_states=len({r["split_group_id"] for r in selected}), rejected=dict(rejected[task]))
    return rows, dict(eligible=len(eligible), selected=len(rows), tasks=tasks,
                      bin_centers_deg=[i * 360 / _BINS for i in range(_BINS)],
                      train_direction_histogram=dict(hist), proposed_direction_histogram=added)
