"""Read offline pick-preference indices with lazy, read-only HDF5 access.

Requires Python 3.8+, h5py and NumPy. Each load opens and closes its own file;
there are no HDF5 handles to share between data-loader workers. Source paths
come exclusively from manifest.json, resolved relative to output_dir.
"""

import copy
import hashlib
import json
import math
from pathlib import Path

import h5py

if __package__:
    from .pick_action_windows import load_window
else:
    from pick_action_windows import load_window


SCHEMA = "libero_cf_pick_preferences_v1"


def _text(row, key, context):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("{}: {} must be a nonempty string".format(context, key))
    return value


def _integer(row, key, context, minimum=0):
    value = row.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError("{}: {} must be an integer >= {}".format(context, key, minimum))
    return value


def _weight(row, context):
    value = row.get("label_weight")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("{}: label_weight must be finite and nonnegative".format(context))


def _index(rows, key, context):
    result = {}
    for number, row in enumerate(rows, 1):
        location = "{} row {}".format(context, number)
        if not isinstance(row, dict):
            raise ValueError("{} must be an object".format(location))
        identifier = _text(row, key, location)
        if identifier in result:
            raise ValueError("{}: duplicate {} {!r}".format(context, key, identifier))
        result[identifier] = row
    return result


def _read_jsonl(path, key):
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise ValueError("{}:{}: invalid JSON".format(path.name, number)) from exc
    return _index(rows, key, path.name)


def _reference(index, identifier, context):
    if not isinstance(identifier, str) or identifier not in index:
        raise ValueError("{}: unknown reference {!r}".format(context, identifier))
    return index[identifier]


class PreferenceDataset:
    """Validated JSON indices with lazy loading of each match's own observation.

    Construction validates index relationships without opening or hashing source
    HDF5 files. Call validate_sources() once to check sizes, or pass
    check_hash=True for an explicit full content-hash check.
    """

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir).resolve()
        with (self.output_dir / "manifest.json").open("r", encoding="utf-8") as stream:
            self.manifest = json.load(stream)
        if not isinstance(self.manifest, dict) or self.manifest.get("schema") != SCHEMA:
            raise ValueError("Expected manifest schema {}".format(SCHEMA))
        if self.manifest.get("run_status") != "complete":
            raise ValueError("Preference manifest run_status must be complete")
        sources = self.manifest.get("sources")
        if not isinstance(sources, list):
            raise ValueError("manifest sources must be a list")
        self._sources = _index(sources, "source_id", "manifest sources")
        for source_id, source in self._sources.items():
            _text(source, "path", source_id)
            _integer(source, "size_bytes", source_id)
            checksum = _text(source, "sha256", source_id)
            if len(checksum) != 64 or any(char not in "0123456789abcdefABCDEF" for char in checksum):
                raise ValueError("{}: sha256 must have 64 hexadecimal characters".format(source_id))
        self._windows = _read_jsonl(self.output_dir / "windows.jsonl", "window_id")
        self._matches = _read_jsonl(self.output_dir / "matches.jsonl", "match_id")
        self._pairs = _read_jsonl(self.output_dir / "pairs.jsonl", "pair_id")
        self._validate_indices()

    def _validate_indices(self):
        split_groups = {}
        for window_id, window in self._windows.items():
            _reference(self._sources, window.get("source_id"), window_id)
            trajectory = _text(window, "trajectory_id", window_id)
            if "/" in trajectory or "\\" in trajectory or trajectory in (".", ".."):
                raise ValueError("{}: trajectory_id must name one /data child".format(window_id))
            _integer(window, "policy_query_id", window_id)
            _integer(window, "window_start", window_id)
            _integer(window, "window_length", window_id, minimum=1)
            for key in ("scene_id", "split_group_id", "split", "label_status"):
                _text(window, key, window_id)
            if window["split"] not in ("train", "validation", "test"):
                raise ValueError("{}: split must be train, validation or test".format(window_id))
            group = window["split_group_id"]
            previous = split_groups.setdefault(group, (window["scene_id"], window["split"]))
            if previous[0] != window["scene_id"]:
                raise ValueError("{}: split_group_id appears in different scenes".format(window_id))
            if previous[1] != window["split"]:
                raise ValueError("{}: split_group_id appears in different splits".format(window_id))
            if window["label_status"] == "auto_labeled":
                _text(window, "window_target_object", window_id)
                _weight(window, window_id)
                if "vlm_opponents" in window:
                    rivals = window["vlm_opponents"]
                    if (not isinstance(rivals, list) or not rivals or window["window_target_object"] in rivals
                            or window["window_target_object"] != window.get("trajectory_picked_object_id")):
                        raise ValueError("{}: invalid VLM winner or opponents".format(window_id))
                    _text(window, "vlm_stage", window_id)

        for match_id, match in self._matches.items():
            window = _reference(self._windows, match.get("window_id"), match_id)
            if window["label_status"] != "auto_labeled":
                raise ValueError("{}: matches require an auto_labeled window".format(match_id))
            for key in ("scene_id", "split"):
                if match.get(key) != window[key]:
                    raise ValueError("{}: {} differs from its window".format(match_id, key))
            scoring_object = _text(match, "scoring_object_id", match_id)
            _text(match, "scoring_prompt", match_id)
            label = match.get("match_label")
            if type(label) is not int or label not in (0, 1):
                raise ValueError("{}: match_label must be 0 or 1".format(match_id))
            if label != int(scoring_object == window["window_target_object"]):
                raise ValueError("{}: match_label disagrees with window_target_object".format(match_id))
            if "vlm_opponents" in window and not label and scoring_object not in window["vlm_opponents"]:
                raise ValueError("{}: negative lacks an accepted VLM comparison".format(match_id))
            _weight(match, match_id)

        for pair_id, pair in self._pairs.items():
            positive = _reference(self._matches, pair.get("positive_match_id"), pair_id)
            negative = _reference(self._matches, pair.get("negative_match_id"), pair_id)
            if positive["match_label"] != 1 or negative["match_label"] != 0:
                raise ValueError("{}: pair requires positive label 1 and negative label 0".format(pair_id))
            for key in ("scene_id", "split"):
                if pair.get(key) != positive[key] or pair.get(key) != negative[key]:
                    raise ValueError("{}: {} differs across pair and matches".format(pair_id, key))
            for side, match in (("positive", positive), ("negative", negative)):
                if pair.get(side + "_window_id") != match["window_id"]:
                    raise ValueError("{}: {}_window_id differs from match".format(pair_id, side))
            positive_window = self._windows[positive["window_id"]]
            negative_window = self._windows[negative["window_id"]]
            if positive_window.get("scene_variant_id") != negative_window.get("scene_variant_id"):
                raise ValueError("{}: scene variants differ across pair".format(pair_id))
            if positive_window.get("task_key") != negative_window.get("task_key"):
                raise ValueError("{}: task differs across pair".format(pair_id))
            pair_type = pair.get("pair_type")
            if pair_type == "instruction_swap":
                if positive["window_id"] != negative["window_id"]:
                    raise ValueError("{}: instruction_swap must use the same window".format(pair_id))
            elif pair_type in ("cross_trajectory", "same_context_action"):
                identity = lambda window: (window["source_id"], window["trajectory_id"])
                if identity(positive_window) == identity(negative_window):
                    raise ValueError("{}: {} must use different trajectories".format(pair_id, pair_type))
                for key in ("scoring_object_id", "scoring_prompt"):
                    if positive[key] != negative[key]:
                        raise ValueError("{}: {} must use the same {}".format(pair_id, pair_type, key))
                positive_phase = _text(positive_window, "phase", pair_id)
                negative_phase = _text(negative_window, "phase", pair_id)
                if positive_phase != negative_phase:
                    raise ValueError("{}: {} must use the same phase".format(pair_id, pair_type))
                if "vlm_opponents" in positive_window or "vlm_opponents" in negative_window:
                    if (positive_window.get("vlm_stage") != negative_window.get("vlm_stage")
                            or negative_window["window_target_object"] not in positive_window.get("vlm_opponents", [])
                            or positive_window["window_target_object"] not in negative_window.get("vlm_opponents", [])):
                        raise ValueError("{}: missing same-stage reciprocal VLM evidence".format(pair_id))
                if pair_type == "same_context_action":
                    if positive_window["split_group_id"] != negative_window["split_group_id"]:
                        raise ValueError("{}: same_context_action must use the same split_group_id".format(pair_id))
                    positive_context = _text(positive_window, "context_key", pair_id)
                    negative_context = _text(negative_window, "context_key", pair_id)
                    if positive_context != negative_context:
                        raise ValueError("{}: same_context_action must use the same context_key".format(pair_id))
            else:
                raise ValueError("{}: unsupported pair_type {!r}".format(pair_id, pair_type))

    def _source_path(self, source_id):
        # Ignore stale absolute source_file values in window rows entirely.
        path = Path(self._sources[source_id]["path"])
        return path if path.is_absolute() else self.output_dir / path

    def validate_sources(self, check_hash=False):
        """Explicitly validate all source sizes and, optionally, SHA-256 hashes.

        Returns one report per source. This is not repeated by load_match().
        """
        reports = []
        for source_id, source in self._sources.items():
            path = self._source_path(source_id)
            size = path.stat().st_size
            if size != source["size_bytes"]:
                raise ValueError("{}: source size_bytes mismatch".format(source_id))
            report = {"source_id": source_id, "path": str(path), "size_bytes": size}
            if check_hash:
                checksum = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                actual = checksum.hexdigest()
                if actual != source["sha256"].lower():
                    raise ValueError("{}: source sha256 mismatch".format(source_id))
                report["sha256"] = actual
            reports.append(report)
        return reports

    def pair_ids(self, split=None, pair_type=None):
        """Return IDs in index order, optionally filtered for a training loader."""
        return [pair_id for pair_id, pair in self._pairs.items()
                if (split is None or pair["split"] == split)
                and (pair_type is None or pair["pair_type"] == pair_type)]

    def iter_review_windows(self):
        """Yield every candidate once, including abstentions, with actual pair membership."""
        paired = {pair[side + "_window_id"] for pair in self._pairs.values()
                  for side in ("positive", "negative")}
        for key, window in self._windows.items():
            yield dict(copy.deepcopy(window), paired=key in paired)

    def load_match(self, match_id):
        match = _reference(self._matches, match_id, "load_match")
        window = self._windows[match["window_id"]]
        with h5py.File(self._source_path(window["source_id"]), "r") as handle:
            schema = handle.attrs.get("schema_version", "")
            if isinstance(schema, bytes):
                schema = schema.decode("utf-8")
            if schema != "libero_cf_pick_v1":
                raise ValueError("{}: unsupported source HDF5 schema".format(match_id))
            path = "data/" + window["trajectory_id"]
            if path not in handle or not isinstance(handle[path], h5py.Group):
                raise ValueError("{}: missing source trajectory {}".format(match_id, path))
            group = handle[path]
            for key in ("scene_id", "split_group_id"):
                value = group.attrs.get(key)
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                if value != window[key]:
                    raise ValueError("{}: {} differs from source trajectory".format(match_id, key))
            query_path = "policy_queries/query_{:06d}".format(window["policy_query_id"])
            if query_path not in group:
                raise ValueError("{}: missing source query".format(match_id))
            if int(group[query_path].attrs.get("observation_index", -1)) != window["window_start"]:
                raise ValueError("{}: window_start differs from query observation_index".format(match_id))
            sample = load_window(group, window["policy_query_id"], window["window_length"])
        # Explicit whitelist prevents future additions to load_window from
        # accidentally introducing oracle labels or later observations.
        inputs = {key: sample[key] for key in ("image", "wrist_image", "state", "actions")}
        inputs["prompt"] = match["scoring_prompt"]
        return {"inputs": inputs, "match_label": match["match_label"],
                "label_weight": match["label_weight"], "metadata": copy.deepcopy(match)}

    def load_pair(self, pair_id):
        pair = _reference(self._pairs, pair_id, "load_pair")
        # Each side resolves its own window/source/query-start observation.
        return {"positive": self.load_match(pair["positive_match_id"]),
                "negative": self.load_match(pair["negative_match_id"]),
                "metadata": copy.deepcopy(pair)}
