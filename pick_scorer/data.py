"""Split-local preference indices and hierarchical sampling, without Torch.

No source HDF5 is opened here. PreferenceDataset validates the JSON index;
training code can resolve the returned window references when it needs arrays.
"""

import copy
import json
from pathlib import Path

import numpy as np

from eval.pick_preference_dataset import PreferenceDataset


def _rows_by_id(path, identifier):
    with path.open("r", encoding="utf-8") as stream:
        return {row[identifier]: row for row in
                (json.loads(line) for line in stream if line.strip())}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("{} must be a positive integer".format(name))
    return int(value)


class PairIndex:
    """Validated references and sampling probabilities for one data split.

    Public dictionaries contain only matches/windows/sources referenced by this
    split's pairs. ``manifest`` retains the complete run metadata. Pair rows keep
    their original fields and add positive_target_object, phase,
    positive_split_group_id, positive_source_id and positive_trajectory_id.

    Sampling divides mass equally at each level: pair type, (scene, positive
    target), phase, positive trajectory, positive window, then individual pair.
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
            pair.update(positive_target_object=positive["scoring_object_id"], phase=phase,
                        positive_split_group_id=window["split_group_id"],
                        positive_source_id=window["source_id"], positive_trajectory_id=window["trajectory_id"])
        self.sampling_weights = self._sampling_weights()

    def _sampling_weights(self):
        weights = np.zeros(len(self.pair_rows), dtype=np.float64)
        if not len(weights):
            return weights
        tree = {}
        for index, pair in enumerate(self.pair_rows):
            keys = (pair["pair_type"], (pair["scene_id"], pair["positive_target_object"]), pair["phase"],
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

        distribute(tree, 1.0)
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
