"""Split-local preference indices and hierarchical sampling, without Torch.

No source HDF5 is opened here. PreferenceDataset validates the JSON index;
training code can resolve the returned window references when it needs arrays.
"""

from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path

import numpy as np

from eval.pick_preference_dataset import PreferenceDataset


MAX_WINDOW_MULTIPLIER = 3.0
ONE_SIDED_SWAP_CAP = 0.25
MOTION_PRIORITY = "motion_priority_v1"
TIER_FACTORS = {"reversal": 6.0, "close": 4.0, "standard": 1.0, "weak": 0.5}
_FLAGS = ("close_start", "static_wrong", "motion_supported", "static_wrong_supported")


def _capped_shares(requested, limits, mass):
    """Allocate mass proportionally, redistributing any excess among unsaturated groups."""
    remaining = requested.copy()
    assigned = {}
    while remaining:
        scale = mass / math.fsum(remaining.values())
        saturated = [key for key, weight in remaining.items() if weight * scale > limits[key]]
        if not saturated:
            assigned.update((key, scale * weight) for key, weight in remaining.items())
            break
        for key in saturated:
            assigned[key] = limits[key]
            mass -= limits[key]
            del remaining[key]
    return assigned


def _rows_by_id(path, identifier):
    with path.open("r", encoding="utf-8") as stream:
        return {row[identifier]: row for row in
                (json.loads(line) for line in stream if line.strip())}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("{} must be a positive integer".format(name))
    return int(value)


def priority_policy(manifest):
    policy = manifest.get("pair_sampling")
    if policy is not None and (policy != MOTION_PRIORITY or manifest.get("sampling_policy") != "task_target_v1"):
        raise ValueError("Unsupported pair_sampling policy or missing task_target_v1")
    return policy


def validate_priority(pair):
    meta = pair.get("sampling")
    if (not isinstance(meta, dict) or not isinstance(meta.get("tier"), str)
            or meta["tier"] not in TIER_FACTORS
            or any(type(meta[k]) is not bool for k in _FLAGS if k in meta)
            or ("start_gap_mm" in meta and (type(meta["start_gap_mm"]) not in (float, int)
                                             or not math.isfinite(meta["start_gap_mm"])))):
        raise ValueError("Invalid motion sampling metadata for " + pair["pair_id"])


def _priority_weights(pairs, base):
    """Preserve task/type/target mass within each active sampling pool."""
    groups = defaultdict(lambda: defaultdict(list))
    weights = base.copy()
    for i, p in enumerate(pairs):
        group = p["task_key"], p["pair_type"], p["positive_target_object"], p.get("one_sided_swap")
        groups[group][p["positive_window_id"]].append(i)
        weights[i] *= TIER_FACTORS[p["sampling"]["tier"]]
    for windows in groups.values():
        # Sum across rivals before applying the cap so extra negatives cannot
        # bypass it. Within the window keep the tilted relative probabilities.
        mass = math.fsum(base[i] for ids in windows.values() for i in ids)
        limits = dict.fromkeys(windows, MAX_WINDOW_MULTIPLIER * mass / len(windows))
        requested = {w: math.fsum(weights[i] for i in ids) for w, ids in windows.items()}
        shares = _capped_shares(requested, limits, mass)
        for w, ids in windows.items():
            weights[ids] *= shares[w] / requested[w]
    return weights


def _limit_swap_mass(pairs, weights, cap):
    """Constrain conditional exposure after task balancing. Leave cross weights alone."""
    swaps = np.array([p["pair_type"] == "instruction_swap" for p in pairs], dtype=bool)
    if cap != ONE_SIDED_SWAP_CAP or any(
            type(p.get("one_sided_swap")) is not bool for p, swap in zip(pairs, swaps) if swap):
        raise ValueError("Invalid one-sided swap sampling metadata")
    extra = swaps & np.array([p.get("one_sided_swap", False) for p in pairs], dtype=bool)
    if extra.sum() > cap * swaps.sum():
        raise ValueError("Too many one-sided training swaps for the requested cap")
    if not extra.any():
        return weights, 0.0
    share = float(weights[extra].sum() / weights[swaps].sum())
    if share > cap:
        weights = weights.copy()
        weights[extra] *= cap / share
        weights[swaps & ~extra] *= (1 - cap) / (1 - share)
        share = cap
    return weights, share


def _priority_report(pairs, base, weights, enabled):
    """Conditional draw probabilities within each type, not raw pair fractions."""
    by_type = {}
    for kind in sorted({p["pair_type"] for p in pairs}):
        ids = [i for i, p in enumerate(pairs) if p["pair_type"] == kind]
        mass = math.fsum(base[i] for i in ids)

        def exposure(indices):
            return {"count": len(indices),
                    "before": math.fsum(base[i] for i in indices) / mass,
                    "after": math.fsum(weights[i] for i in indices) / mass}

        tiers = {t: exposure([i for i in ids if pairs[i]["sampling"]["tier"] == t]) for t in TIER_FACTORS}
        flags = {f: exposure([i for i in ids if pairs[i]["sampling"].get(f)]) for f in _FLAGS
                 if all(f in pairs[i]["sampling"] for i in ids)}
        by_type[kind] = {key: {t: v[key] for t, v in tiers.items()} for key in ("count", "before", "after")}
        by_type[kind].update(flags=flags, type_mass=mass)
    return {"policy": MOTION_PRIORITY, "enabled": enabled, "factors": dict(TIER_FACTORS),
            "max_window_multiplier": MAX_WINDOW_MULTIPLIER, "by_type": by_type}


class PairIndex:
    """Validated references and sampling probabilities for one data split.

    Public dictionaries contain only matches/windows/sources referenced by this
    split's pairs. ``manifest`` retains the complete run metadata. Pair rows keep
    their original fields and add positive_target_object, phase,
    positive_split_group_id, positive_source_id and positive_trajectory_id.

    Unified indices split mass by task, pair type, positive target, phase,
    positive trajectory, positive window, then individual pair. Legacy indices
    use pair type and (scene, positive target) as the first two levels and
    divide equally at each level. Motion priorities tilt training draws only,
    with a cap per positive window within each task/type/target and swap pool.
    A one-sided swap limit can then redistribute mass between the two pools.
    A trajectory identity includes source_id to avoid conflating demo names in
    different HDF5 files. An empty split has an empty weight vector and cannot be
    sampled; any nonempty split's weights sum to one.
    """

    def __init__(self, preferences_dir, split):
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test")
        self.preferences_dir = Path(preferences_dir).resolve()
        self.split = split
        validated = PreferenceDataset(self.preferences_dir)
        self.manifest = copy.deepcopy(validated.manifest)
        selected_ids = set(validated.pair_ids(split=split))
        pairs = _rows_by_id(self.preferences_dir / "pairs.jsonl", "pair_id")
        matches = _rows_by_id(self.preferences_dir / "matches.jsonl", "match_id")
        windows = _rows_by_id(self.preferences_dir / "windows.jsonl", "window_id")
        self.pair_rows = [copy.deepcopy(row) for pair_id, row in pairs.items() if pair_id in selected_ids]
        match_ids = set()
        for pair in self.pair_rows:
            match_ids.update((pair["positive_match_id"], pair["negative_match_id"]))
        self.matches = {match_id: copy.deepcopy(row) for match_id, row in matches.items() if match_id in match_ids}
        window_ids = {row["window_id"] for row in self.matches.values()}
        self.windows = {window_id: copy.deepcopy(row) for window_id, row in windows.items() if window_id in window_ids}
        source_ids = {row["source_id"] for row in self.windows.values()}
        self.source_manifest = {row["source_id"]: copy.deepcopy(row) for row in self.manifest["sources"]
                                if row["source_id"] in source_ids}
        self.source_paths = {}
        for source_id, source in self.source_manifest.items():
            path = Path(source["path"])
            self.source_paths[source_id] = path if path.is_absolute() else self.preferences_dir / path

        for pair in self.pair_rows:
            positive = self.matches[pair["positive_match_id"]]
            window = self.windows[positive["window_id"]]
            phase = window.get("phase")
            if not isinstance(phase, str) or not phase.strip():
                raise ValueError("{}: positive window needs a nonempty phase".format(pair["pair_id"]))
            if phase == "common_prefix":
                raise ValueError("common_prefix windows cannot supply preference pairs")
            pair.update(positive_target_object=positive["scoring_object_id"], phase=phase,
                        positive_split_group_id=window["split_group_id"],
                        positive_source_id=window["source_id"], positive_trajectory_id=window["trajectory_id"])
            if self.manifest.get("sampling_policy") == "task_target_v1":
                key = window.get("task_key")
                if not key or pair.setdefault("task_key", key) != key:
                    raise ValueError("Missing or inconsistent task_key for " + pair["pair_id"])
        self.phase_prior = self.manifest.get("phase_sampling_weights")
        if self.phase_prior is not None:
            if (not isinstance(self.phase_prior, dict) or not self.phase_prior
                    or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                           for value in self.phase_prior.values())
                    or any(row["phase"] not in self.phase_prior for row in self.pair_rows)):
                raise ValueError("phase_sampling_weights must give a positive finite weight for each paired phase")
        base = self.sampling_weights = self._sampling_weights()
        self.priority_sampling = None
        self.one_sided_swap_fraction = None
        policy = priority_policy(self.manifest)
        if policy:
            for pair in self.pair_rows:
                validate_priority(pair)
            if split == "train":
                self.sampling_weights = _priority_weights(self.pair_rows, base)
        if split == "train" and "one_sided_swap_cap" in self.manifest:
            self.sampling_weights, self.one_sided_swap_fraction = _limit_swap_mass(
                self.pair_rows, self.sampling_weights, self.manifest["one_sided_swap_cap"])
        if policy:
            self.priority_sampling = _priority_report(self.pair_rows, base, self.sampling_weights, split == "train")
        phase_mass = Counter()
        for row, weight in zip(self.pair_rows, self.sampling_weights):
            phase_mass[row["phase"]] += float(weight)
        self.phase_sampling = {
            "requested": self.phase_prior,
            "expected": dict(phase_mass),
            "max_window_multiplier": MAX_WINDOW_MULTIPLIER if self.phase_prior else None,
        }

    def _sampling_weights(self):
        weights = np.zeros(len(self.pair_rows), dtype=np.float64)
        if not len(weights):
            return weights
        tree = {}
        task_balance = self.manifest.get("sampling_policy") == "task_target_v1"
        for index, pair in enumerate(self.pair_rows):
            head = ((pair["task_key"], pair["pair_type"], pair["positive_target_object"]) if task_balance
                    else (pair["pair_type"], (pair["scene_id"], pair["positive_target_object"])))
            keys = head + (pair["phase"],
                    (pair["positive_source_id"], pair["positive_trajectory_id"]), pair["positive_window_id"])
            node = tree
            for key in keys[:-1]:
                node = node.setdefault(key, {})
            node.setdefault(keys[-1], []).append(index)

        def distribute(node, mass):
            if isinstance(node, list):
                weights[node] = mass / len(node)
                return
            child_mass = mass / len(node)
            for child in node.values():
                distribute(child, child_mass)

        if self.phase_prior is None:
            distribute(tree, 1.0)
        else:
            if task_balance:
                raise ValueError("Legacy phase priors cannot be combined with task_target_v1")
            for targets in tree.values():
                target_mass = 1.0 / len(tree) / len(targets)
                for phases in targets.values():
                    # Count distinct positive windows, so adding negatives cannot
                    # induce more exposure. Unavailable phases receive no mass.
                    sizes = {p: sum(map(len, trajectories.values())) for p, trajectories in phases.items()}
                    cap = MAX_WINDOW_MULTIPLIER * target_mass / sum(sizes.values())
                    phase_mass = _capped_shares(
                        {p: self.phase_prior[p] for p in phases},
                        {p: cap * size for p, size in sizes.items()}, target_mass)
                    for phase, trajectories in phases.items():
                        # Preserve equal trajectory exposure unless a short
                        # trajectory would exceed the per-window cap.
                        trajectory_mass = _capped_shares(
                            dict.fromkeys(trajectories, 1.0),
                            {t: cap * len(windows) for t, windows in trajectories.items()}, phase_mass[phase])
                        for trajectory, windows in trajectories.items():
                            distribute(windows, trajectory_mass[trajectory])
        weights /= weights.sum()
        return weights

    def iter_unique_windows(self):
        """Yield each referenced window once, from this split only.

        Includes positive and negative sides. For normalization use an index
        constructed with split='train'; this method never loads image/state data
        or follows another split's source references.
        """
        for window in self.windows.values():
            yield copy.deepcopy(window)

    def make_batch_indices(self, batch_size, num_batches, seed):
        """Return weighted replacement samples of shape (num_batches, batch_size)."""
        batch_size = _positive_integer(batch_size, "batch_size")
        num_batches = _positive_integer(num_batches, "num_batches")
        if not len(self.pair_rows):
            raise ValueError("Cannot sample an empty {} split".format(self.split))
        rng = np.random.default_rng(seed)
        return rng.choice(len(self.pair_rows), size=(num_batches, batch_size),
                          replace=True, p=self.sampling_weights)
