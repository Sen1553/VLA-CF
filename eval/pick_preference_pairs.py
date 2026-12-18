"""Deterministic split and preference indices for reviewed/auto-labeled windows.

Instruction swaps reuse a single window. Cross-trajectory comparisons preserve
each window's own observation and action, including for shared initial states.
"""

from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import random


SPLITS = ("train", "validation", "test")


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{} must be a nonempty string".format(name))
    return value


def _integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("{} must be an integer".format(name))
    if minimum is not None and value < minimum:
        raise ValueError("{} must be >= {}".format(name, minimum))
    return value


def _digest(*parts):
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _rng(seed, *parts):
    return random.Random(int(_digest(seed, *parts), 16))


def assign_splits(groups, train_fraction=0.7, validation_fraction=0.1, seed=7):
    """Shuffle distinct groups within each scene, then floor train/validation.

    Input order and repeated group records do not affect the assignment. A group
    identifier must belong to exactly one scene. The remaining groups are test.
    """
    _integer(seed, "seed")
    for name, value in (("train_fraction", train_fraction),
                        ("validation_fraction", validation_fraction)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("{} must be a finite fraction in [0, 1]".format(name))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("{} must be a finite fraction in [0, 1]".format(name))
    if train_fraction + validation_fraction > 1:
        raise ValueError("train_fraction + validation_fraction must be <= 1")
    scenes, owners = defaultdict(set), {}
    for row in groups:
        group = _identifier(row["split_group_id"], "split_group_id")
        scene = _identifier(row["scene_id"], "scene_id")
        if group in owners and owners[group] != scene:
            raise ValueError("split_group_id {!r} belongs to multiple scenes".format(group))
        owners[group] = scene
        scenes[scene].add(group)
    result = {}
    for scene in sorted(scenes):
        identifiers = sorted(scenes[scene])
        _rng(seed, "split", scene).shuffle(identifiers)
        n_train = math.floor(len(identifiers) * train_fraction)
        n_validation = math.floor(len(identifiers) * validation_fraction)
        for index, group in enumerate(identifiers):
            result[group] = ("train" if index < n_train else
                             "validation" if index < n_train + n_validation else "test")
    return result


def _validate_windows(windows):
    rows, seen, groups, trajectories = [], set(), {}, {}
    required = ("window_id", "source_id", "trajectory_id", "scene_id",
                "split_group_id", "phase", "window_target_object")
    for original in windows:
        row = dict(original)
        for name in required:
            _identifier(row[name], name)
        if row["window_id"] in seen:
            raise ValueError("Duplicate window_id: {}".format(row["window_id"]))
        seen.add(row["window_id"])
        if row["split"] not in SPLITS:
            raise ValueError("split must be train, validation or test")
        weight = row["label_weight"]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("label_weight must be finite and nonnegative")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("label_weight must be finite and nonnegative")
        row["label_weight"] = float(weight)
        context = row.get("context_key")  # Optional metadata on older windows.
        if context is not None and not isinstance(context, str):
            raise ValueError("context_key must be a string or None")
        group, scene, split = row["split_group_id"], row["scene_id"], row["split"]
        # Source scene/group still define the split. OOD object replacements
        # sharing that scene must not share prompts or negative pools.
        row["pool_scene"] = _identifier(row.get("scene_variant_id", scene), "scene_variant_id")
        if group in groups and groups[group] != (scene, split):
            raise ValueError("split_group_id {!r} crosses scene or split".format(group))
        groups[group] = (scene, split)
        trajectory = (row["source_id"], row["trajectory_id"])
        owner = (scene, group, split)
        if trajectory in trajectories and trajectories[trajectory] != owner:
            raise ValueError("Trajectory {!r} crosses scene, group or split".format(trajectory))
        trajectories[trajectory] = owner
        rows.append(row)
    return sorted(rows, key=lambda row: row["window_id"])


def _trajectory_candidates(pool, excluded, rng, rank=None):
    """Yield distinct windows, rotating trajectories before reusing a trajectory."""
    trajectories = sorted(trajectory for trajectory in pool if trajectory != excluded)
    rng.shuffle(trajectories)
    if rank is not None:
        ordered = [sorted(pool[t], key=rank) for t in trajectories]
        ordered.sort(key=lambda group: rank(group[0]))
        for depth in range(max((len(group) for group in ordered), default=0)):
            for group in ordered:
                if depth < len(group):
                    yield group[depth]
        return
    queue = deque(trajectories)
    remaining = {}
    while queue:
        trajectory = queue.popleft()
        if trajectory not in remaining:
            candidates = sorted(pool[trajectory], key=lambda row: row["window_id"])
            rng.shuffle(candidates)
            remaining[trajectory] = candidates
        candidates = remaining[trajectory]
        yield candidates.pop()
        if candidates:
            queue.append(trajectory)


def _similarity_rank(row, motions, usage):
    """Favor shared resets, matching gripper state and nearby geometry within phase."""
    start = motions[row["window_id"]]

    def rank(other):
        end = motions[other["window_id"]]
        targets = (row["window_target_object"], other["window_target_object"])
        cost = math.dist(start["start"], end["start"]) + math.dist(start["grip"], end["grip"])
        cost += sum(math.dist(start["objects"][k], end["objects"][k]) for k in targets) / 2
        # Prefer a fresh example over reusing an almost identical nearest neighbor.
        return (row["split_group_id"] != other["split_group_id"], start["closed"] != end["closed"],
                cost + 0.015 * usage[other["window_id"]], cost,
                abs(row["window_start"] - other["window_start"]), other["window_id"])
    return rank


def _query_rank(row, usage):
    """Favor a repeat from the same reset, then the closest query time."""
    def rank(other):
        return (row["split_group_id"] != other["split_group_id"],
                abs(row["window_start"] - other["window_start"]), usage[other["window_id"]])
    return rank


def _vlm_prompts(rows, catalogs):
    """Keep exactly the explicit comparisons won, including never-picked rivals."""
    prompts = {}
    owners = {}
    for row in rows:
        key = row["window_id"]
        scene = row["pool_scene"]
        target = row["window_target_object"]
        if owners.setdefault(scene, row["scene_id"]) != row["scene_id"]:
            raise ValueError("{}: scene variant belongs to multiple scenes".format(key))
        if row["phase"] != "directed_motion":
            raise ValueError("{}: VLM comparisons require directed_motion".format(key))
        _identifier(row.get("vlm_stage"), "vlm_stage")
        _integer(row.get("window_start"), "window_start", 0)
        rivals = row.get("vlm_opponents")
        if not isinstance(rivals, list) or not rivals:
            raise ValueError("{}: vlm_opponents must be a nonempty list".format(key))
        for rival in rivals:
            _identifier(rival, "vlm_opponents entry")
        if target in rivals or len(set(rivals)) != len(rivals):
            raise ValueError("{}: vlm_opponents must be distinct and exclude the winner".format(key))
        if not {target, *rivals}.issubset(catalogs.get(scene, {})):
            raise ValueError("{}: VLM comparison object missing from scene catalog".format(key))
        if row.get("trajectory_picked_object_id", target) != target:
            raise ValueError("{}: winner disagrees with the actual pick".format(key))
        prompts[key] = sorted([target] + rivals)
    return prompts


def _context_distance(row, other, contexts):
    """Dimensionless distance between the two start views and relative geometries.

    No post-action images, progress or language features are used for matching.
    Old plans lack geometry and can still use both start images.
    """
    left, right = (contexts[w["window_id"]] for w in (row, other))
    visual = math.dist(left["rgb"], right["rgb"]) / math.sqrt(len(left["rgb"]))
    a, b = left.get("relative_mm"), right.get("relative_mm")
    if not a or not b:
        return visual
    names = (row["window_target_object"], other["window_target_object"])
    # Scale by the distance to the objects, so the units and table size do
    # not determine the relative weight of visual and geometric similarity.
    difference = sum(math.dist(a[k], b[k]) for k in names)
    scale = sum(math.hypot(*v[k]) for k in names for v in (a, b))
    return visual + difference / max(scale, 1e-9)


def validate_catalogs(catalogs):
    """Reject ambiguous prompts before planning any paid comparisons."""
    for scene, catalog in catalogs.items():
        _identifier(scene, "catalog scene_id")
        prompt_owners = {}
        for target, prompt in catalog.items():
            _identifier(target, "catalog object_id")
            _identifier(prompt, "scoring_prompt")
            normalized = " ".join(prompt.casefold().split()).rstrip(".")
            _identifier(normalized, "normalized scoring_prompt")
            if normalized in prompt_owners:
                raise ValueError("{}: objects {!r} and {!r} have the same scoring_prompt".format(
                    scene, prompt_owners[normalized], target))
            prompt_owners[normalized] = target


def comparison_catalogs(manifest):
    """Use exactly the same legal, uniquely named instances at plan and build time."""
    catalogs = manifest["catalogs"]
    validate_catalogs(catalogs)
    legal = manifest.get("candidate_objects", {})
    return {scene: {k: p for k, p in choices.items() if k in legal.get(scene, choices)}
            for scene, choices in catalogs.items()}


def build_pairs(windows, catalogs, min_train_trajectories=2, max_cross_negatives=2, seed=7, *,
                motions=None, vlm=False, start_contexts=None):
    """Return match rows, bounded preference rows and a JSON-serializable report.

    The scene catalog supplies swap candidates. Only cross-trajectory pairs
    require train-supported targets. With VLM votes, each window can win only
    against its explicitly approved opponents. A reciprocal pair of judgments
    produces both action rankings or neither, subject to the per-window budget.
    """
    _integer(seed, "seed")
    _integer(min_train_trajectories, "min_train_trajectories", 1)
    _integer(max_cross_negatives, "max_cross_negatives", 0)
    rows = _validate_windows(windows)
    validate_catalogs(catalogs)
    train_trajectories = defaultdict(lambda: defaultdict(set))
    task_trajectories = defaultdict(lambda: defaultdict(set))
    for row in rows:
        if row["split"] == "train":
            trajectory = (row["source_id"], row["trajectory_id"])
            scene, target = row["pool_scene"], row["window_target_object"]
            train_trajectories[scene][target].add(trajectory)
            task_trajectories[scene, row.get("task_key")][target].add(trajectory)
    scenes = sorted(set(catalogs) | {row["pool_scene"] for row in rows})
    # Multiple tasks may share a layout. A held-out task must not provide
    # enough trajectories to activate cross comparisons in another task.
    cross_support = {key: {target for target, ids in groups.items()
                           if target in catalogs.get(key[0], {}) and len(ids) >= min_train_trajectories}
                     for key, groups in task_trajectories.items()}
    active = {scene: sorted({target for (layout, _), targets in cross_support.items()
                             if layout == scene for target in targets}) for scene in scenes}

    def cross_objects(row):
        return cross_support.get((row["pool_scene"], row.get("task_key")), ())

    swap_objects = {scene: sorted(catalogs.get(scene, {})) for scene in scenes}
    opponents = _vlm_prompts(rows, catalogs) if vlm else {}
    supported = [row for row in rows if row["window_target_object"] in swap_objects[row["pool_scene"]]
                 and len(swap_objects[row["pool_scene"]]) > 1]
    by_id = {row["window_id"]: row for row in supported}
    for row in supported:
        if row["phase"] != "target_selection":
            continue
        links = row.get("selection_links", [])
        if not links or len({link["window_id"] for link in links}) != len(links):
            raise ValueError("target_selection requires distinct paired windows")
        allowed = {row["window_target_object"]}
        for link in links:
            other = by_id.get(link["window_id"])
            if (other is None or other["window_target_object"] != link["other_object"]
                    or other["window_target_object"] == row["window_target_object"]
                    or any(row[k] != other[k] for k in ("split", "scene_id", "pool_scene", "phase", "window_start"))
                    or (row["source_id"], row["trajectory_id"]) == (other["source_id"], other["trajectory_id"])
                    or not any(back["window_id"] == row["window_id"] for back in other.get("selection_links", []))):
                raise ValueError("Invalid reciprocal target_selection link")
            allowed.add(link["other_object"])
        opponents[row["window_id"]] = sorted(allowed)

    def prompts(row):
        return opponents.get(row["window_id"], swap_objects[row["pool_scene"]])

    matches, pairs, match_ids = [], [], {}
    for row in supported:
        for target in prompts(row):
            match_id = "match_" + _digest(row["window_id"], target)[:24]
            match_ids[(row["window_id"], target)] = match_id
            matches.append({
                "match_id": match_id, "window_id": row["window_id"],
                "split": row["split"], "scene_id": row["scene_id"],
                "scoring_object_id": target, "scoring_prompt": catalogs[row["pool_scene"]][target],
                "match_label": int(target == row["window_target_object"]),
                "label_weight": row["label_weight"],
            })

    def add_pair(kind, positive, negative, positive_target, negative_target):
        positive_id = match_ids[(positive["window_id"], positive_target)]
        negative_id = match_ids[(negative["window_id"], negative_target)]
        pairs.append({
            "pair_id": "pair_" + _digest(kind, positive_id, negative_id)[:24],
            "pair_type": kind, "split": positive["split"], "scene_id": positive["scene_id"],
            "positive_match_id": positive_id, "negative_match_id": negative_id,
            "positive_window_id": positive["window_id"], "negative_window_id": negative["window_id"],
        })

    def pool_key(row, opponent):
        context = (row["pool_scene"], row.get("task_key"), row["split"], row["phase"])
        return context + (row["vlm_stage"], opponent) if vlm else context

    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in supported:
        own_target = row["window_target_object"]
        cross_targets = cross_objects(row)
        trajectory = (row["source_id"], row["trajectory_id"])
        for target in prompts(row):
            if target != own_target:
                add_pair("instruction_swap", row, row, own_target, target)
                if vlm and own_target in cross_targets and target in cross_targets:
                    # Index B>A under A so an A>B window cannot draw B>C here.
                    pools[pool_key(row, target)][own_target][trajectory].append(row)
        if not vlm and own_target in cross_targets:
            pools[pool_key(row, None)][own_target][trajectory].append(row)

    # A and B may each beat many *other* prompts. For the action comparison,
    # require A>B and B>A in the same stage and split. Select nearest edges
    # globally, with both directions consuming one slot on each endpoint.
    if vlm and max_cross_negatives:
        edges = []
        for row in supported:
            own = row["window_target_object"]
            if own not in cross_objects(row):
                continue
            for rival, pool in pools[pool_key(row, own)].items():
                if own >= rival or rival not in prompts(row):
                    continue
                for trajectory, candidates in pool.items():
                    if trajectory == (row["source_id"], row["trajectory_id"]):
                        continue
                    for other in candidates:
                        distance = _context_distance(row, other, start_contexts) if start_contexts else 0.
                        edges.append((distance, row["split_group_id"] != other["split_group_id"],
                                      abs(row["window_start"] - other["window_start"]),
                                      row["window_id"], other["window_id"]))
        degree = Counter()
        for _, _, _, left, right in sorted(edges):
            if max(degree[left], degree[right]) >= max_cross_negatives:
                continue
            for a, b in ((left, right), (right, left)):
                target = by_id[a]["window_target_object"]
                add_pair("cross_trajectory", by_id[a], by_id[b], target, target)
                degree[a] += 1

    usage = Counter()
    for row in supported:
        if vlm or max_cross_negatives == 0:
            break
        trajectory = (row["source_id"], row["trajectory_id"])
        own_target = row["window_target_object"]
        if own_target not in cross_objects(row):
            continue
        context = pool_key(row, own_target)
        if row["phase"] == "target_selection":
            links = [link for link in row["selection_links"] if link["other_object"] in cross_objects(row)]
            for link in links[:max_cross_negatives]:
                add_pair("cross_trajectory", row, by_id[link["window_id"]], own_target, own_target)
            continue
        targets = sorted(target for target, pool in pools[context].items()
                         if target != own_target
                         and any(key != trajectory for key in pool))
        _rng(seed, "targets", row["window_id"]).shuffle(targets)
        rank = _similarity_rank(row, motions, usage) if motions is not None else None
        if row["phase"] == "directed_motion":
            rank = _query_rank(row, usage)
        if rank is not None:
            targets.sort(key=lambda target: min(rank(w) for group in pools[context][target].values() for w in group))
        queues = {
            target: _trajectory_candidates(pools[context][target], trajectory,
                                           _rng(seed, "candidates", row["window_id"], target), rank)
            for target in targets
        }
        target_queue = deque(targets)
        sampled = 0
        while target_queue and sampled < max_cross_negatives:
            target = target_queue.popleft()
            negative = next(queues[target], None)
            if negative is None:
                continue
            add_pair("cross_trajectory", row, negative, own_target, own_target)
            usage[negative["window_id"]] += 1
            target_queue.append(target)
            sampled += 1

    pair_counts_by_scene = Counter((by_id[p["positive_window_id"]]["pool_scene"], p["split"], p["pair_type"])
                                   for p in pairs)
    negatives = defaultdict(Counter)
    for match in matches:
        if not match["match_label"]:
            negatives[by_id[match["window_id"]]["pool_scene"], match["split"]][match["scoring_object_id"]] += 1
    by_scene = {}
    warnings = []
    for scene in scenes:
        scene_rows = [row for row in rows if row["pool_scene"] == scene]
        observed = {row["window_target_object"] for row in scene_rows}
        report_targets = sorted(observed | set(catalogs.get(scene, {})))
        unsupported = Counter(row["window_target_object"] for row in scene_rows
                              if row["window_id"] not in by_id)
        split_counts = {}
        for split in SPLITS:
            split_rows = [row for row in scene_rows if row["split"] == split]
            # Count distinct trajectories, never windows or repeated prompts.
            trajectory_sets, initial_state_sets = defaultdict(set), defaultdict(set)
            for row in split_rows:
                target = row["window_target_object"]
                trajectory_sets[target].add((row["source_id"], row["trajectory_id"]))
                initial_state_sets[target].add(row["split_group_id"])
            eligible = [row for row in split_rows if row["window_id"] in by_id]
            observed_targets = sorted({row["window_target_object"] for row in split_rows})
            supported_targets = sorted({row["window_target_object"] for row in eligible})
            negative_counts = negatives[scene, split]
            negative_only = sorted(set(negative_counts) - set(supported_targets))
            split_counts[split] = {
                "input_windows": len(split_rows), "supported_windows": len(eligible),
                "observed_objects": observed_targets, "supported_objects": supported_targets,
                "trajectory_counts_by_target": {target: len(trajectory_sets[target]) for target in report_targets},
                "initial_state_counts_by_target": {target: len(initial_state_sets[target]) for target in report_targets},
                "swap_negative_counts": dict(sorted(negative_counts.items())),
                "negative_only_objects": negative_only,
                "instruction_swap_pairs": pair_counts_by_scene[scene, split, "instruction_swap"],
                "cross_trajectory_pairs": pair_counts_by_scene[scene, split, "cross_trajectory"],
            }
            if split == "train" and negative_only:
                warnings.append("{}: training targets seen only as swap negatives: {}".format(
                    scene, ", ".join(negative_only)))
            if not split_rows:
                warnings.append("{}: {} has no labeled windows".format(scene, split))
            elif not eligible:
                warnings.append("{}: {} has no uniquely described comparisons".format(scene, split))
            elif len(supported_targets) < 2:
                warnings.append("{}: {} covers only one positive target; no between-target action pairs".format(
                    scene, split))
            elif vlm and max_cross_negatives and len(active[scene]) >= 2 and not split_counts[split]["cross_trajectory_pairs"]:
                warnings.append("{}: {} has no reciprocal VLM comparisons across trajectories "
                                "at the same stage".format(scene, split))
        by_scene[scene] = {
            "catalog_objects": sorted(catalogs.get(scene, {})), "active_objects": active[scene],
            "train_trajectory_counts": {target: len(train_trajectories[scene][target])
                                        for target in report_targets},
            "train_initial_state_counts": dict(split_counts["train"]["initial_state_counts_by_target"]),
            "unsupported_windows_by_target": dict(sorted(unsupported.items())),
            "split_counts": split_counts,
        }
        if max_cross_negatives and len(active[scene]) < 2:
            warnings.append("{}: only {} train-supported target(s); no cross_trajectory pairs".format(
                scene, len(active[scene])))
        if unsupported:
            warnings.append("{}: {} windows excluded without a unique target and opponent".format(
                scene, sum(unsupported.values())))
    if not rows:
        warnings.append("No labeled windows were supplied")
    pair_counts = Counter(pair["pair_type"] for pair in pairs)
    report = {
        "active_objects": active, "swap_candidates": swap_objects, "scenes": by_scene,
        "counts": {
            "input_windows": len(rows), "supported_windows": len(supported),
            "unsupported_windows": len(rows) - len(supported), "matches": len(matches), "pairs": len(pairs),
            "instruction_swap_pairs": pair_counts["instruction_swap"],
            "cross_trajectory_pairs": pair_counts["cross_trajectory"],
        },
        "split_counts": {split: {
            "input_windows": sum(row["split"] == split for row in rows),
            "supported_windows": sum(row["split"] == split for row in supported),
            "matches": sum(row["split"] == split for row in matches),
            "pairs": sum(row["split"] == split for row in pairs),
            "instruction_swap_pairs": sum(row["split"] == split and row["pair_type"] == "instruction_swap"
                                          for row in pairs),
            "cross_trajectory_pairs": sum(row["split"] == split and row["pair_type"] == "cross_trajectory"
                                          for row in pairs),
        } for split in SPLITS},
        "parameters": {"min_train_trajectories": min_train_trajectories, "threshold_scope": "cross_trajectory",
                       "max_cross_negatives": max_cross_negatives, "seed": seed},
        "warnings": warnings,
    }
    if vlm:
        report["parameters"]["vlm"] = True
    return matches, pairs, report
