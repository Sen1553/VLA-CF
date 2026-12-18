"""End-to-end offline preference construction and loading from real small HDF5."""

from collections import defaultdict
import contextlib
import dataclasses
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import h5py
import numpy as np

from eval import build_pick_preferences as builder
from eval.pick_preference_dataset import PreferenceDataset


OBJECTS = ("milk_1", "ketchup_1", "salad_dressing_1", "basket_1")
COLLECTION_PROMPT = "pick up the salad dressing and place it in the basket"


def write_source(path):
    """Ten initial-state groups, each with a milk and a ketchup pick.

    Every episode has three complete queries. Both targets are approached
    from the gap between them. Only the third query crosses the pick event.
    """
    n, first = 15, 13
    with h5py.File(path, "w") as handle:
        handle.attrs.update({
            "schema_version": "libero_cf_pick_v1", "run_status": "complete",
            "config_json": json.dumps({"lift_height": 0.03, "num_steps_wait": 0}),
            "detector_version": "fixture", "collection_stop_mode": "finish_query_after_pick",
        })
        for initial in range(10):
            for target_index in (0, 1):
                episode = initial * 2 + target_index
                marker = 20 + 5 * episode
                target = OBJECTS[target_index]
                group = handle.create_group("data/demo_{}".format(episode))
                group.attrs.update({
                    "scene_id": "object_scene", "task_id": 0, "task_key": "fixture",
                    "split_group_id": "object_scene/init_{}".format(initial),
                    "init_state_id": initial, "repeat_id": target_index,
                    "status": "complete", "end_reason": "pick_complete", "pick_valid": True,
                    "requested_object_id": OBJECTS[2], "collection_prompt": COLLECTION_PROMPT,
                    "actual_picked_object_id": target, "first_picked_object_id": target,
                    "pick_matches_prompt": 0, "num_samples": n, "num_observations": n + 1,
                    "first_pick_observation_index": first, "pick_end_observation_index": first,
                    "episode_end_observation_index": n, "post_pick_steps": n - first,
                    "task_spec_json": json.dumps({"conditions": [
                        "in {} basket_1_contain_region".format(name) for name in OBJECTS[:3]]}),
                })
                group.create_dataset("object_names", data=np.asarray(OBJECTS, dtype=h5py.string_dtype()))
                positions = np.tile(np.asarray([
                    [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.7, 0.3, 0.0], [0.2, 0.5, 0.0],
                ]), (n + 1, 1, 1))
                positions[first:, target_index, 0] += [0.0, 0.02, 0.04]
                positions[first:, target_index, 2] = [0.05, 0.06, 0.07]
                eef = np.tile([0.2, -0.25, 0.0], (n + 1, 1))
                side = 1 if target_index == 0 else -1
                eef[5:first + 1, 0] = positions[0, target_index, 0] + side * np.linspace(0.11, 0.01, 9)
                eef[5:first + 1, 1] = 0.0
                eef[first:] = positions[first:, target_index] + [side * 0.01, 0.0, 0.0]
                quats = np.tile([0.0, 0.0, 0.0, 1.0], (n + 1, 1))
                actions = np.zeros((n, 7), dtype=float)
                actions[:, 6] = -1.0
                actions[5:, 0] = (target_index + 1) * 0.01 + initial * 0.0001
                actions[5:, 1] = np.arange(10) / 1000.0
                actions[first - 1:, 6] = 1.0
                frames = np.stack([np.full((2, 3, 3), marker + t, dtype=np.uint8)
                                   for t in range(n + 1)])
                state = np.zeros((n + 1, 8), dtype=float)
                state[:, :3] = eef
                state[:, 3] = marker / 100.0
                state[:, 6:] = 0.04
                for name, values in (
                    ("actions", actions), ("image", frames), ("wrist_image", frames + 40),
                    ("state", state), ("obs/ee_pos", eef), ("obs/eef_quat", quats),
                    ("policy_query_id", np.repeat(np.arange(3), 5)),
                    ("policy_query_step", np.tile(np.arange(5), 3)),
                    ("label_evidence/object_positions", positions),
                    ("label_evidence/grasp_contact", np.zeros((n + 1, len(OBJECTS)), dtype=bool)),
                    ("label_evidence/lift_height", positions[:, :, 2] - positions[0, :, 2]),
                ):
                    group.create_dataset(name, data=values)
                for query_id, start in enumerate((0, 5, 10)):
                    query = group.create_group("policy_queries/query_{:06d}".format(query_id))
                    # An unexecuted suffix cannot be used as training actions.
                    proposal = np.concatenate([actions[start:start + 5], np.full((5, 7), 9999.0)])
                    query.create_dataset("actions", data=proposal)
                    query.attrs.update({"observation_index": start, "executed_steps": 5,
                                        "planned_execution_steps": 5})


def read_rows(output, name):
    return [json.loads(line) for line in (output / (name + ".jsonl")).read_text(encoding="utf-8").splitlines()]


class BuildPickPreferencesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "picks.hdf5"
        self.output = self.directory / "preferences"
        write_source(self.source)
        self.args = builder.Args(hdf5_path=self.source, output_dir=self.output, label_mode="legacy")

    def build(self, args=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return builder.build_pick_preferences(args or self.args)

    def test_complete_build_can_load_every_pair_without_modifying_source(self):
        original_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        report = self.build()
        self.assertEqual(report["episodes"], 20)
        self.assertEqual(report["eligible_episodes"], 20)
        self.assertEqual(report["candidate_windows"], 60)
        self.assertEqual(report["auto_labeled_windows"], 40)
        dataset = PreferenceDataset(self.output)
        self.assertEqual(dataset.validate_sources(check_hash=True)[0]["sha256"], original_hash)
        self.assertEqual(set(dataset.manifest["active_objects"]["object_scene"]), set(OBJECTS[:2]))
        self.assertGreater(len(dataset.pair_ids()), 0)
        for pair_id in dataset.pair_ids():
            pair = dataset.load_pair(pair_id)
            for side, expected in (("positive", 1), ("negative", 0)):
                item = pair[side]
                self.assertEqual(item["match_label"], expected)
                self.assertEqual(set(item["inputs"]), {"image", "wrist_image", "state", "actions", "prompt"})
                self.assertEqual(item["inputs"]["actions"].shape, (5, 7))
                self.assertFalse(np.any(item["inputs"]["actions"] == 9999.0))
                if expected == 1:
                    self.assertNotEqual(item["inputs"]["prompt"], COLLECTION_PROMPT)
        self.assertTrue(any(m["scoring_prompt"] == COLLECTION_PROMPT and m["match_label"] == 0
                            for m in read_rows(self.output, "matches")))
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), original_hash)
        self.assertEqual({path.name for path in self.output.iterdir()}, {
            "manifest.json", "report.json", "episodes.jsonl", "windows.jsonl", "matches.jsonl", "pairs.jsonl"})

    def test_multiple_grasp_targets_excludes_whole_trajectory_before_pairing(self):
        with h5py.File(self.source, "r+") as handle:
            group = handle["data/demo_0"]
            # Brief grip on ketchup before the milk pick, in the ambiguous prefix.
            group["actions"][1, 6] = 1.0
            group["policy_queries/query_000000/actions"][1, 6] = 1.0
            group["label_evidence/grasp_contact"][2, 1] = True
        report = self.build()
        self.assertEqual(report["episode_exclusions"], {"multiple_grasp_targets": 1})
        self.assertEqual(report["eligible_episodes"], 19)
        self.assertEqual(report["selected_windows"], 38)
        self.assertEqual(report["groups_per_split"], {"train": 7, "validation": 1, "test": 2})
        episodes = {row["trajectory_id"]: row for row in read_rows(self.output, "episodes")}
        rejected = episodes["demo_0"]
        self.assertFalse(rejected["eligible"])
        self.assertEqual(rejected["exclusion_reason"], "multiple_grasp_targets")
        self.assertEqual(rejected["other_grasps"][0]["object_id"], "ketchup_1")
        self.assertEqual(rejected["selected_windows"], 0)
        self.assertEqual(rejected["split"], episodes["demo_1"]["split"])
        self.assertEqual(episodes["demo_1"]["selected_windows"], 2)
        windows = read_rows(self.output, "windows")
        excluded = [row for row in windows if row["trajectory_id"] == "demo_0"]
        self.assertEqual(len(excluded), 3)
        for row in excluded:
            self.assertFalse(row["selected_for_training"])
            self.assertIsNone(row["window_target_object"])
            self.assertEqual(row["abstain_reason"], "multiple_grasp_targets")
        rejected_ids = {row["window_id"] for row in excluded}
        self.assertTrue(rejected_ids.isdisjoint(row["window_id"] for row in read_rows(self.output, "matches")))
        pairs = read_rows(self.output, "pairs")
        self.assertEqual({p["pair_type"] for p in pairs}, {"instruction_swap", "cross_trajectory"})
        for side in ("positive_window_id", "negative_window_id"):
            self.assertTrue(rejected_ids.isdisjoint(p[side] for p in pairs))
        self.assertEqual(len(PreferenceDataset(self.output).pair_ids()), len(pairs))

    def test_cross_trajectory_pairs_load_each_sides_own_query_start(self):
        self.build()
        dataset = PreferenceDataset(self.output)
        windows = {row["window_id"]: row for row in read_rows(self.output, "windows")}
        pair_ids = dataset.pair_ids(pair_type="cross_trajectory")
        self.assertTrue(pair_ids)
        pair = dataset.load_pair(pair_ids[0])
        self.assertEqual(pair["positive"]["inputs"]["prompt"], pair["negative"]["inputs"]["prompt"])
        with h5py.File(self.source, "r") as handle:
            for side in ("positive", "negative"):
                window = windows[pair["metadata"][side + "_window_id"]]
                group = handle["data/" + window["trajectory_id"]]
                start = window["window_start"]
                for key in ("image", "wrist_image", "state"):
                    np.testing.assert_array_equal(pair[side]["inputs"][key], group[key][start])
                np.testing.assert_array_equal(pair[side]["inputs"]["actions"], group["actions"][start:start + 5])
                self.assertFalse(np.array_equal(pair[side]["inputs"]["image"], group["image"][-1]))
        for key in ("image", "wrist_image", "state", "actions"):
            self.assertFalse(np.array_equal(pair["positive"]["inputs"][key], pair["negative"]["inputs"][key]), key)

    def test_instruction_swap_changes_only_scoring_prompt_and_label(self):
        self.build()
        dataset = PreferenceDataset(self.output)
        pair_ids = dataset.pair_ids(pair_type="instruction_swap")
        self.assertTrue(pair_ids)
        pair = dataset.load_pair(pair_ids[0])
        for key in ("image", "wrist_image", "state", "actions"):
            np.testing.assert_array_equal(pair["positive"]["inputs"][key], pair["negative"]["inputs"][key])
        self.assertNotEqual(pair["positive"]["inputs"]["prompt"], pair["negative"]["inputs"]["prompt"])
        self.assertEqual(pair["positive"]["match_label"], 1)
        self.assertEqual(pair["negative"]["match_label"], 0)

    def test_initial_groups_never_leak_across_splits_or_pair_sides(self):
        report = self.build()
        self.assertEqual(report["groups_per_split"], {"train": 7, "validation": 1, "test": 2})
        episodes = read_rows(self.output, "episodes")
        ownership, counts = defaultdict(set), defaultdict(int)
        for row in episodes:
            ownership[row["split_group_id"]].add(row["split"])
            counts[row["split_group_id"]] += 1
        self.assertEqual(len(ownership), 10)
        self.assertTrue(all(len(values) == 1 for values in ownership.values()))
        self.assertTrue(all(count == 2 for count in counts.values()))
        windows = {row["window_id"]: row for row in read_rows(self.output, "windows")}
        for row in windows.values():
            self.assertIn(row["split"], ownership[row["split_group_id"]])
            self.assertEqual(row["collection_prompt"], COLLECTION_PROMPT)
            if row["window_start"] == 0:
                self.assertEqual(row["label_status"], "abstained")
                self.assertFalse(row["selected_for_training"])
        for match in read_rows(self.output, "matches"):
            self.assertEqual(match["split"], windows[match["window_id"]]["split"])
        for pair in read_rows(self.output, "pairs"):
            for side in ("positive", "negative"):
                self.assertEqual(pair["split"], windows[pair[side + "_window_id"]]["split"])
        dataset = PreferenceDataset(self.output)
        for split in ("train", "validation", "test"):
            self.assertTrue(dataset.pair_ids(split=split))

    def test_existing_output_cannot_be_overwritten(self):
        self.build()
        saved = {path.name: path.read_bytes() for path in self.output.iterdir()}
        source_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual({path.name: path.read_bytes() for path in self.output.iterdir()}, saved)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), source_hash)
        with self.assertRaises(FileExistsError):
            self.build(dataclasses.replace(self.args, output_dir=self.source))
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), source_hash)

    def test_duplicate_source_path_is_rejected_before_output_is_created(self):
        args = dataclasses.replace(self.args, additional_hdf5_paths=(self.source,))
        with self.assertRaisesRegex(ValueError, "Duplicate input path"):
            self.build(args)
        self.assertFalse(self.output.exists())

    def test_identical_hdf5_under_another_filename_cannot_duplicate_samples(self):
        duplicate = self.directory / "same_picks.hdf5"
        shutil.copyfile(self.source, duplicate)
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (self.source, duplicate)}
        args = dataclasses.replace(self.args, additional_hdf5_paths=(duplicate,))
        with self.assertRaisesRegex(ValueError, "Duplicate HDF5 content"):
            self.build(args)
        self.assertFalse(self.output.exists())
        self.assertEqual({path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}, before)

    def test_unsupported_relation_is_not_silently_rendered_as_basket_instruction(self):
        with h5py.File(self.source, "r+") as handle:
            handle["data/demo_0"].attrs["task_spec_json"] = json.dumps({
                "conditions": ["on milk_1 plate_1"]})
        source_hash = hashlib.sha256(self.source.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "other relations"):
            self.build()
        self.assertFalse(self.output.exists())
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), source_hash)

    def test_source_that_is_still_collecting_is_rejected(self):
        with h5py.File(self.source, "r+") as handle:
            handle.attrs["run_status"] = "collecting"
        with self.assertRaisesRegex(ValueError, "actively collecting"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_rebuilding_to_new_directory_is_deterministic(self):
        self.build()
        second_output = self.directory / "preferences_again"
        self.build(dataclasses.replace(self.args, output_dir=second_output))
        for name in ("episodes", "windows", "matches", "pairs"):
            self.assertEqual(read_rows(self.output, name), read_rows(second_output, name))
        self.assertEqual(PreferenceDataset(self.output).pair_ids(), PreferenceDataset(second_output).pair_ids())


if __name__ == "__main__":
    unittest.main()
