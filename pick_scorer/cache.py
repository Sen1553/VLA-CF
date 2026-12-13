"""Read frozen features, and fit normalization using unique TRAIN windows only."""

import json
from pathlib import Path

import h5py
import numpy as np

from .common import file_sha256, preference_fingerprint, read_jsonl


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


class FeatureCache:
    def __init__(self, path, preferences_dir):
        self.path = Path(path)
        stat = self.path.stat()
        self._signature = (stat.st_size, stat.st_mtime_ns)
        self.sha256 = file_sha256(self.path)
        self.fingerprint = preference_fingerprint(preferences_dir)
        matches = {row["match_id"]: row for row in read_jsonl(Path(preferences_dir) / "matches.jsonl")}
        with h5py.File(self.path, "r") as handle:
            if handle.attrs.get("schema") != "pick_scorer_features_v1":
                raise ValueError("Unsupported frozen-feature cache schema")
            if handle.attrs.get("run_status") != "complete":
                raise ValueError("Feature cache is incomplete")
            if handle.attrs.get("preferences_fingerprint") != self.fingerprint:
                raise ValueError("Feature cache does not match these preference indices")
            self.encoder_metadata = json.loads(_text(handle.attrs["encoder_json"]))
            self.match_ids = [_text(x) for x in handle["match_ids"][:]]
            window_ids = [_text(x) for x in handle["window_ids"][:]]
            splits = [_text(x) for x in handle["splits"][:]]
            if not self.match_ids or len(set(self.match_ids)) != len(self.match_ids):
                raise ValueError("Cache match_ids must be nonempty and unique")
            n = len(self.match_ids)
            if len(window_ids) != n or len(splits) != n:
                raise ValueError("Cache metadata lengths disagree")
            for identifier, window, split in zip(self.match_ids, window_ids, splits):
                if identifier not in matches or matches[identifier]["window_id"] != window or matches[identifier]["split"] != split:
                    raise ValueError("Cache match/window/split provenance disagrees with indices")
            shape = handle["context"].shape
            if len(shape) != 3 or shape[0] != n or min(shape[1:]) < 1:
                raise ValueError("Invalid context shape")
            self.context_length, self.context_dim = shape[1:]
            self.horizon = handle["actions"].shape[1] if handle["actions"].ndim == 3 else 0
            for key, expected in (("context_mask", shape[:2]), ("state", (n, 8)),
                                  ("actions", (n, self.horizon, 7))):
                if handle[key].shape != expected or self.horizon < 1:
                    raise ValueError("Invalid cache shape for " + key)
        self._row = {identifier: i for i, identifier in enumerate(self.match_ids)}
        self._check_unchanged()

    def _check_unchanged(self):
        stat = self.path.stat()
        if (stat.st_size, stat.st_mtime_ns) != self._signature:
            raise ValueError("Feature cache changed while in use")

    def require_index(self, index):
        missing = sorted(set(index.matches) - set(self._row))
        if missing:
            raise ValueError("Cache lacks {} matches for {}; export this split first".format(len(missing), index.split))
        if any(row["window_length"] != self.horizon for row in index.iter_unique_windows()):
            raise ValueError("Cache action horizon differs from preference windows")

    def fetch(self, match_ids):
        self._check_unchanged()
        if not match_ids:
            raise ValueError("Cannot fetch an empty feature batch")
        indices = np.asarray([self._row[identifier] for identifier in match_ids], dtype=np.int64)
        unique, inverse = np.unique(indices, return_inverse=True)
        with h5py.File(self.path, "r") as handle:
            result = {key: handle[key][unique][inverse].astype(np.float32)
                      for key in ("context", "state", "actions")}
            result["context_mask"] = handle["context_mask"][unique][inverse].astype(bool)
        if any(not np.isfinite(result[key]).all() for key in ("context", "state", "actions")):
            raise ValueError("Nonfinite cached features/state/actions")
        if not result["context_mask"].any(axis=1).all():
            raise ValueError("Every example needs at least one valid context token")
        result["context"] *= result["context_mask"][..., None]
        return result

    def fit_normalization(self, index, min_std=0.01):
        self._check_unchanged()
        if index.split != "train":
            raise ValueError("Normalization must be fitted on train only")
        if not np.isfinite(min_std) or min_std <= 0:
            raise ValueError("min_std must be positive and finite")
        self.require_index(index)
        chosen = {}
        for match_id, match in sorted(index.matches.items()):
            chosen.setdefault(match["window_id"], match_id)
        if not chosen:
            raise ValueError("No training windows for normalization")
        # Read only numerical state/actions, never images or validation/test rows.
        indices = sorted(self._row[identifier] for identifier in chosen.values())
        with h5py.File(self.path, "r") as handle:
            states = handle["state"][indices].astype(np.float64)
            actions = handle["actions"][indices].astype(np.float64).reshape(-1, 7)
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("Nonfinite training normalization data")
        return {"state_mean": states.mean(0).tolist(),
                "state_std": np.maximum(states.std(0), min_std).tolist(),
                "action_mean": actions.mean(0).tolist(),
                "action_std": np.maximum(actions.std(0), min_std).tolist(),
                "fit_split": "train", "unique_windows": len(chosen), "min_std": min_std}


def pair_batch(index, cache, positions):
    rows = [index.pair_rows[int(i)] for i in positions]
    positives = [row["positive_match_id"] for row in rows]
    negatives = [row["negative_match_id"] for row in rows]
    batch = cache.fetch(positives + negatives)
    # Both sides have the same phase. Use the weaker confidence if weights differ.
    batch["pair_weight"] = np.asarray([
        min(index.matches[p]["label_weight"], index.matches[n]["label_weight"])
        for p, n in zip(positives, negatives)], dtype=np.float32)
    return batch, rows
