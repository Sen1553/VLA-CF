"""Preference index integrity and observation ownership with real small HDF5s."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import pick_preference_dataset as preferences


def write_source(path, marker, split_group, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs["schema_version"] = "libero_cf_pick_v1"
        group = handle.create_group("data/demo_0")
        group.attrs.update({"status": "complete", "end_reason": "pick_complete", "pick_valid": True,
                            "actual_picked_object_id": target, "scene_id": "scene_a",
                            "split_group_id": split_group, "num_samples": 5, "num_observations": 6})
        actions = np.arange(35, dtype=np.float64).reshape(5, 7) / 100 + marker
        group.create_dataset("actions", data=actions)
        group.create_dataset("state", data=np.arange(48, dtype=np.float64).reshape(6, 8) + marker)
        frames = np.stack([np.full((2, 2, 3), marker + t, dtype=np.uint8) for t in range(6)])
        group.create_dataset("image", data=frames)
        group.create_dataset("wrist_image", data=frames + 20)
        group.create_dataset("policy_query_id", data=np.zeros(5, dtype=np.int64))
        group.create_dataset("policy_query_step", data=np.arange(5))
        # Labels and a visibly different terminal image must never become inputs.
        group.create_dataset("label_evidence/object_positions", data=np.full((6, 2, 3), 9999.))
        query = group.create_group("policy_queries/query_000000")
        query.create_dataset("actions", data=np.concatenate([actions, np.full((5, 7), 9999.)]))
        query.attrs.update({"observation_index": 0, "executed_steps": 5})


class PreferenceDatasetTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "original"
        self.output.mkdir()
        self.source_paths = [self.output / "sources/a.hdf5", self.output / "sources/b.hdf5"]
        write_source(self.source_paths[0], 10, "scene_a/init_a", "milk_1")
        write_source(self.source_paths[1], 70, "scene_a/init_b", "ketchup_1")
        self.manifest = {"schema": preferences.SCHEMA, "run_status": "complete", "sources": []}
        for i, path in enumerate(self.source_paths):
            self.manifest["sources"].append({"source_id": "source_{}".format(i),
                "path": str(path.relative_to(self.output)), "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.window_rows = [{"window_id": "window_{}".format(i), "source_id": "source_{}".format(i),
            "trajectory_id": "demo_0", "policy_query_id": 0, "window_start": 0, "window_length": 5,
            "scene_id": "scene_a", "split_group_id": "scene_a/init_{}".format("a" if i == 0 else "b"),
            "split": "train", "window_target_object": "milk_1" if i == 0 else "ketchup_1",
            "phase": "approach", "context_key": None,
            "label_status": "auto_labeled", "label_weight": .8,
            "source_file": "Z:/obsolete/never-open-this.hdf5"} for i in range(2)]
        self.match_rows = [
            {"match_id": "milk_positive", "window_id": "window_0", "split": "train", "scene_id": "scene_a",
             "scoring_object_id": "milk_1", "scoring_prompt": "pick up the milk", "match_label": 1, "label_weight": .8},
            {"match_id": "ketchup_negative", "window_id": "window_0", "split": "train", "scene_id": "scene_a",
             "scoring_object_id": "ketchup_1", "scoring_prompt": "pick up the ketchup", "match_label": 0, "label_weight": .8},
            {"match_id": "milk_negative", "window_id": "window_1", "split": "train", "scene_id": "scene_a",
             "scoring_object_id": "milk_1", "scoring_prompt": "pick up the milk", "match_label": 0, "label_weight": .7},
        ]
        self.pair_rows = [
            {"pair_id": "swap", "pair_type": "instruction_swap", "split": "train", "scene_id": "scene_a",
             "positive_match_id": "milk_positive", "negative_match_id": "ketchup_negative",
             "positive_window_id": "window_0", "negative_window_id": "window_0"},
            {"pair_id": "cross", "pair_type": "cross_trajectory", "split": "train", "scene_id": "scene_a",
             "positive_match_id": "milk_positive", "negative_match_id": "milk_negative",
             "positive_window_id": "window_0", "negative_window_id": "window_1"},
        ]
        self.write_indices()

    def write_indices(self):
        (self.output / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        for name, rows in (("windows", self.window_rows), ("matches", self.match_rows), ("pairs", self.pair_rows)):
            (self.output / (name + ".jsonl")).write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_cross_trajectory_keeps_each_sides_observation_and_actions(self):
        dataset = preferences.PreferenceDataset(self.output)
        pair = dataset.load_pair("cross")
        for side, marker, expected_label in (("positive", 10, 1), ("negative", 70, 0)):
            item = pair[side]
            self.assertEqual(set(item), {"inputs", "match_label", "label_weight", "metadata"})
            self.assertEqual(set(item["inputs"]), {"image", "wrist_image", "state", "actions", "prompt"})
            self.assertEqual(item["match_label"], expected_label)
            self.assertEqual(item["inputs"]["prompt"], "pick up the milk")
            np.testing.assert_array_equal(item["inputs"]["image"], np.full((2, 2, 3), marker, dtype=np.uint8))
            np.testing.assert_array_equal(item["inputs"]["wrist_image"], np.full((2, 2, 3), marker + 20, dtype=np.uint8))
            np.testing.assert_array_equal(item["inputs"]["state"], np.arange(8) + marker)
            np.testing.assert_array_equal(item["inputs"]["actions"], np.arange(35).reshape(5, 7) / 100 + marker)
        self.assertEqual(pair["negative"]["label_weight"], .7)
        self.assertEqual(pair["metadata"], self.pair_rows[1])

    def test_instruction_swap_reuses_only_same_window_and_changes_prompt(self):
        pair = preferences.PreferenceDataset(self.output).load_pair("swap")
        for key in ("image", "wrist_image", "state", "actions"):
            np.testing.assert_array_equal(pair["positive"]["inputs"][key], pair["negative"]["inputs"][key])
        self.assertNotEqual(pair["positive"]["inputs"]["prompt"], pair["negative"]["inputs"]["prompt"])
        self.assertEqual(pair["positive"]["match_label"], 1)
        self.assertEqual(pair["negative"]["match_label"], 0)

    def make_same_context_pair(self):
        self.pair_rows[1]["pair_type"] = "same_context_action"
        for row in self.window_rows:
            row.update(split_group_id="scene_a/init_a", context_key="shared_observation_context")
        with h5py.File(self.source_paths[1], "r+") as handle:
            handle["data/demo_0"].attrs["split_group_id"] = "scene_a/init_a"
        source = self.manifest["sources"][1]
        source["size_bytes"] = self.source_paths[1].stat().st_size
        source["sha256"] = hashlib.sha256(self.source_paths[1].read_bytes()).hexdigest()
        self.write_indices()

    def test_same_context_action_loads_each_sides_own_arrays(self):
        self.make_same_context_pair()
        dataset = preferences.PreferenceDataset(self.output)
        self.assertEqual(dataset.pair_ids(pair_type="same_context_action"), ["cross"])
        pair = dataset.load_pair("cross")
        self.assertEqual(pair["metadata"]["pair_type"], "same_context_action")
        # Even a supplied context-key equality is not permission to replace a
        # side's source arrays with the other side's observation.
        self.assertEqual(pair["positive"]["inputs"]["image"][0, 0, 0], 10)
        self.assertEqual(pair["negative"]["inputs"]["image"][0, 0, 0], 70)
        self.assertEqual(pair["positive"]["inputs"]["prompt"], pair["negative"]["inputs"]["prompt"])
        dataset.validate_sources(check_hash=True)

    def test_same_context_action_rejects_missing_or_different_context_and_group(self):
        self.make_same_context_pair()
        for key, value in (("context_key", None), ("context_key", ""), ("context_key", " "),
                           ("context_key", "other_context"), ("split_group_id", "scene_a/init_b")):
            with self.subTest(key=key, value=value):
                previous = self.window_rows[1][key]
                self.window_rows[1][key] = value
                self.write_indices()
                with self.assertRaisesRegex(ValueError, key):
                    preferences.PreferenceDataset(self.output)
                self.window_rows[1][key] = previous

    def test_same_context_action_rejects_same_trajectory_phase_or_prompt_mismatch(self):
        self.make_same_context_pair()
        for row, key, value, message in (
            (self.window_rows[1], "source_id", "source_0", "different trajectories"),
            (self.window_rows[1], "phase", "lift", "same phase"),
            (self.match_rows[2], "scoring_prompt", "different instruction", "same scoring_prompt"),
        ):
            with self.subTest(key=key):
                previous = row[key]
                row[key] = value
                self.write_indices()
                with self.assertRaisesRegex(ValueError, message):
                    preferences.PreferenceDataset(self.output)
                row[key] = previous

    def test_cross_trajectory_requires_matching_nonempty_phase(self):
        for value in ("lift", None, ""):
            with self.subTest(phase=value):
                self.window_rows[1]["phase"] = value
                self.write_indices()
                with self.assertRaisesRegex(ValueError, "phase"):
                    preferences.PreferenceDataset(self.output)

    def test_split_values_are_limited_to_train_validation_test(self):
        for split in ("train", "validation", "test", "val", "excluded"):
            with self.subTest(split=split):
                for row in self.window_rows + self.match_rows + self.pair_rows:
                    row["split"] = split
                self.write_indices()
                if split in ("train", "validation", "test"):
                    self.assertEqual(preferences.PreferenceDataset(self.output).pair_ids(split=split), ["swap", "cross"])
                else:
                    with self.assertRaisesRegex(ValueError, "split must be"):
                        preferences.PreferenceDataset(self.output)

    def test_one_split_group_cannot_cross_scenes_or_splits(self):
        self.window_rows[1]["split_group_id"] = self.window_rows[0]["split_group_id"]
        for key, value, message in (("scene_id", "scene_b", "different scenes"),
                                    ("split", "test", "different splits")):
            with self.subTest(key=key):
                previous = self.window_rows[1][key]
                self.window_rows[1][key] = value
                self.write_indices()
                with self.assertRaisesRegex(ValueError, message):
                    preferences.PreferenceDataset(self.output)
                self.window_rows[1][key] = previous

    def test_pair_ids_filters_without_opening_sources(self):
        with patch.object(preferences.h5py, "File", side_effect=AssertionError("unexpected source read")):
            dataset = preferences.PreferenceDataset(self.output)
            self.assertEqual(dataset.pair_ids(), ["swap", "cross"])
            self.assertEqual(dataset.pair_ids(split="train", pair_type="cross_trajectory"), ["cross"])
            self.assertEqual(dataset.pair_ids(split="validation"), [])

    def test_loads_are_read_only_and_open_no_persistent_handles(self):
        before = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        dataset = preferences.PreferenceDataset(self.output)
        original = h5py.File
        handles = []

        def open_readonly(path, mode, **kwargs):
            self.assertEqual(mode, "r")
            handle = original(path, mode, **kwargs)
            handles.append(handle)
            return handle

        with patch.object(preferences.h5py, "File", side_effect=open_readonly):
            result = dataset.load_pair("cross")
            self.assertEqual(len(handles), 2)
            self.assertTrue(all(not handle.id.valid for handle in handles))
            dataset.load_match("milk_positive")
        self.assertEqual(result["positive"]["inputs"]["actions"].shape, (5, 7))
        for path, contents in before.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_relative_sources_work_after_moving_entire_output(self):
        moved = self.directory / "relocated"
        shutil.move(str(self.output), str(moved))
        dataset = preferences.PreferenceDataset(moved)
        self.assertEqual(dataset.load_pair("cross")["negative"]["inputs"]["image"][0, 0, 0], 70)
        self.assertEqual(len(dataset.validate_sources(check_hash=True)), 2)

    def test_absolute_manifest_path_is_supported_and_window_source_file_ignored(self):
        self.manifest["sources"][0]["path"] = str(self.source_paths[0].resolve())
        self.write_indices()
        sample = preferences.PreferenceDataset(self.output).load_match("milk_positive")
        self.assertEqual(sample["inputs"]["image"][0, 0, 0], 10)

    def test_explicit_source_validation_checks_sizes_and_optional_hash(self):
        dataset = preferences.PreferenceDataset(self.output)
        with patch.object(preferences.hashlib, "sha256", side_effect=AssertionError("implicit hashing")):
            dataset.validate_sources()
            dataset.load_match("milk_positive")
        self.assertEqual(len(dataset.validate_sources(check_hash=True)), 2)
        self.manifest["sources"][0]["sha256"] = "0" * 64
        self.write_indices()
        dataset = preferences.PreferenceDataset(self.output)
        dataset.validate_sources(check_hash=False)
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            dataset.validate_sources(check_hash=True)
        self.manifest["sources"][0]["size_bytes"] += 1
        self.write_indices()
        with self.assertRaisesRegex(ValueError, "size_bytes mismatch"):
            preferences.PreferenceDataset(self.output).validate_sources()

    def test_rejects_incomplete_or_wrong_schema_manifest(self):
        for change in ({"run_status": "collecting"}, {"run_status": "error"}, {"schema": "old"}):
            with self.subTest(change=change):
                manifest = dict(self.manifest, **change)
                (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    preferences.PreferenceDataset(self.output)

    def test_rejects_duplicate_ids_in_all_indices(self):
        collections = [self.manifest["sources"], self.window_rows, self.match_rows, self.pair_rows]
        for rows in collections:
            with self.subTest(id_field=next(iter(rows[0]))):
                rows.append(copy.deepcopy(rows[0]))
                self.write_indices()
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    preferences.PreferenceDataset(self.output)
                rows.pop()

    def test_rejects_missing_references_and_unlabeled_match_window(self):
        cases = [(self.window_rows[0], "source_id", "absent"),
                 (self.match_rows[0], "window_id", "absent"),
                 (self.pair_rows[0], "negative_match_id", "absent"),
                 (self.pair_rows[0], "positive_window_id", "absent"),
                 (self.window_rows[0], "label_status", "unreviewed")]
        for row, key, value in cases:
            with self.subTest(key=key):
                previous = row[key]
                row[key] = value
                self.write_indices()
                with self.assertRaises(ValueError):
                    preferences.PreferenceDataset(self.output)
                row[key] = previous

    def test_unlabeled_annotation_rows_are_retained_but_not_required_to_have_target(self):
        extra = dict(self.window_rows[0], window_id="unreviewed", label_status="unreviewed",
                     window_target_object=None, label_weight=None)
        self.window_rows.append(extra)
        self.write_indices()
        self.assertEqual(preferences.PreferenceDataset(self.output).pair_ids(), ["swap", "cross"])

    def test_rejects_split_scene_label_and_pair_window_mismatches(self):
        cases = [(self.match_rows[0], "split", "validation"), (self.match_rows[0], "scene_id", "other"),
                 (self.match_rows[0], "match_label", 0), (self.match_rows[0], "match_label", True),
                 (self.pair_rows[0], "split", "validation"), (self.pair_rows[0], "scene_id", "other"),
                 (self.pair_rows[0], "positive_match_id", "ketchup_negative"),
                 (self.pair_rows[0], "negative_window_id", "window_1")]
        for row, key, value in cases:
            with self.subTest(key=key, value=value):
                previous = row[key]
                row[key] = value
                self.write_indices()
                with self.assertRaises(ValueError):
                    preferences.PreferenceDataset(self.output)
                row[key] = previous

    def test_rejects_instruction_swap_across_windows_and_cross_with_different_prompt(self):
        self.pair_rows[1]["pair_type"] = "instruction_swap"
        self.write_indices()
        with self.assertRaisesRegex(ValueError, "same window"):
            preferences.PreferenceDataset(self.output)
        self.pair_rows[1]["pair_type"] = "cross_trajectory"
        self.match_rows[2]["scoring_prompt"] = "pick up a different item"
        self.write_indices()
        with self.assertRaisesRegex(ValueError, "same scoring_prompt"):
            preferences.PreferenceDataset(self.output)

    def test_rejects_cross_trajectory_pair_with_same_source_trajectory(self):
        self.window_rows[1].update(source_id="source_0", split_group_id="scene_a/init_a")
        self.write_indices()
        with self.assertRaisesRegex(ValueError, "different trajectories"):
            preferences.PreferenceDataset(self.output)

    def test_checks_window_start_against_query_and_uses_existing_window_validation(self):
        self.window_rows[0]["window_start"] = 1
        self.write_indices()
        with self.assertRaisesRegex(ValueError, "window_start"):
            preferences.PreferenceDataset(self.output).load_match("milk_positive")
        self.window_rows[0]["window_start"] = 0
        self.write_indices()
        with h5py.File(self.source_paths[0], "r+") as handle:
            handle["data/demo_0/actions"][0, 0] = -999.
        with self.assertRaisesRegex(ValueError, "recorded proposal prefix"):
            preferences.PreferenceDataset(self.output).load_match("milk_positive")

    def test_rejects_missing_hdf5_group_query_and_wrong_scene(self):
        for key, value, message in (("trajectory_id", "missing", "missing source trajectory"),
                                    ("policy_query_id", 99, "missing source query"),
                                    ("split_group_id", "other", "differs from source trajectory")):
            with self.subTest(key=key):
                previous = self.window_rows[0][key]
                self.window_rows[0][key] = value
                self.write_indices()
                with self.assertRaisesRegex(ValueError, message):
                    preferences.PreferenceDataset(self.output).load_match("milk_positive")
                self.window_rows[0][key] = previous

    def test_returned_metadata_mutation_does_not_change_subsequent_samples(self):
        dataset = preferences.PreferenceDataset(self.output)
        pair = dataset.load_pair("cross")
        pair["metadata"]["positive_match_id"] = "absent"
        pair["positive"]["metadata"]["scoring_prompt"] = "changed"
        self.assertEqual(dataset.load_pair("cross")["positive"]["inputs"]["prompt"], "pick up the milk")
        with self.assertRaisesRegex(ValueError, "unknown reference"):
            dataset.load_pair("absent")

    def test_direct_script_style_import_does_not_need_simulator_packages(self):
        path = Path(preferences.__file__)
        spec = importlib.util.spec_from_file_location("standalone_preference_dataset", path)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", [str(path.parent)] + sys.path):
            spec.loader.exec_module(module)
        self.assertEqual(module.PreferenceDataset(self.output).load_match("milk_positive")["match_label"], 1)


if __name__ == "__main__":
    unittest.main()
