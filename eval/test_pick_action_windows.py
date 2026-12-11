"""Executed-window alignment and provenance checks using real temporary HDF5."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval import pick_action_windows as windows


def add_episode(data, name="demo_0", **attributes):
    group = data.create_group(name)
    group.attrs.update({
        "status": "complete", "end_reason": "pick_complete", "pick_valid": True,
        "actual_picked_object_id": "bbq_sauce_1", "pick_matches_prompt": 0,
        "scene_id": "object04", "split_group_id": "object04/init-hash",
        "collection_prompt": "pick up the salad dressing and place it in the basket",
        "num_samples": 12, "num_observations": 13,
    })
    group.attrs.update(attributes)
    actions = np.arange(12 * 7, dtype=np.float64).reshape(12, 7) / 100
    group.create_dataset("actions", data=actions)
    frames = np.arange(13 * 2 * 3 * 3, dtype=np.uint8).reshape(13, 2, 3, 3)
    group.create_dataset("image", data=frames)
    group.create_dataset("wrist_image", data=frames + 20)
    group.create_dataset("state", data=np.arange(13 * 8, dtype=np.float64).reshape(13, 8))
    group.create_dataset("policy_query_id", data=[0] * 5 + [1] * 5 + [2] * 2)
    group.create_dataset("policy_query_step", data=list(range(5)) * 2 + [0, 1])
    for query_id, start, executed in ((0, 0, 5), (1, 5, 5), (2, 10, 2)):
        query = group.create_group("policy_queries/query_{:06d}".format(query_id))
        proposal = np.full((10, 7), 9999.0)
        proposal[:executed] = actions[start:start + executed]
        query.create_dataset("actions", data=proposal)
        query.attrs.update({"observation_index": start, "executed_steps": executed})
    return group


class PickActionWindowsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "picks.hdf5"
        with h5py.File(self.path, "w") as handle:
            handle.attrs["schema_version"] = "libero_cf_pick_v1"
            add_episode(handle.create_group("data"))

    def test_index_selects_complete_executed_prefixes_and_leaves_labels_unreviewed(self):
        records, counts = windows.build_window_index(self.path)
        self.assertEqual([row["window_start"] for row in records], [0, 5])
        self.assertEqual(counts["candidate_windows"], 2)
        self.assertEqual(counts["queries_skipped_length"], 1)
        self.assertEqual(records[0]["source_file"], str(self.path.resolve()))
        self.assertEqual(records[0]["trajectory_picked_object_id"], "bbq_sauce_1")
        for row in records:
            self.assertEqual(row["label_status"], "unreviewed")
            self.assertIsNone(row["match_label"])
            self.assertIsNone(row["scoring_prompt"])
            self.assertIsNone(row["window_target_object"])

    def test_load_uses_query_start_images_and_executed_actions_without_future_inputs(self):
        with h5py.File(self.path, "r") as handle:
            group = handle["data/demo_0"]
            sample = windows.load_window(group, 1)
            self.assertEqual(set(sample), {"image", "wrist_image", "state", "actions"})
            for camera in ("image", "wrist_image", "state"):
                np.testing.assert_array_equal(sample[camera], group[camera][5])
            np.testing.assert_array_equal(sample["actions"], group["actions"][5:10])
            self.assertEqual(sample["actions"].shape, (5, 7))
            self.assertFalse(np.any(sample["actions"] == 9999))
            with self.assertRaisesRegex(ValueError, "executed_steps"):
                windows.load_window(group, 2)

    def test_wrong_object_valid_picks_remain_but_unconfirmed_or_unfinished_episodes_do_not(self):
        with h5py.File(self.path, "r+") as handle:
            data = handle["data"]
            add_episode(data, "demo_1", pick_valid=False, end_reason="no_pick_timeout")
            for index, status in enumerate(("error", "interrupted", "collecting"), 2):
                add_episode(data, "demo_{}".format(index), status=status)
            with self.assertRaisesRegex(ValueError, "not a complete"):
                windows.load_window(data["demo_1"], 0)
        records, counts = windows.build_window_index(self.path)
        self.assertEqual({row["trajectory_id"] for row in records}, {"demo_0"})
        self.assertEqual(counts["episodes_skipped"], 4)

    def test_repeats_keep_same_split_group(self):
        with h5py.File(self.path, "r+") as handle:
            add_episode(handle["data"], "demo_1")
        records, _ = windows.build_window_index(self.path)
        self.assertEqual(len(records), 4)
        self.assertEqual({row["split_group_id"] for row in records}, {"object04/init-hash"})

    def test_wrong_query_mapping_or_step_is_rejected(self):
        for field, bad_value in (("policy_query_id", 0), ("policy_query_step", 4)):
            with self.subTest(field=field):
                with h5py.File(self.path, "r+") as handle:
                    dataset = handle["data/demo_0/" + field]
                    previous = dataset[5]
                    dataset[5] = bad_value
                with self.assertRaisesRegex(ValueError, "alignment mismatch"):
                    windows.build_window_index(self.path)
                with h5py.File(self.path, "r+") as handle:
                    handle["data/demo_0/" + field][5] = previous

    def test_action_and_proposal_disagreement_is_rejected(self):
        with h5py.File(self.path, "r+") as handle:
            handle["data/demo_0/policy_queries/query_000001/actions"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "differ"):
            windows.build_window_index(self.path)

    def test_uncommitted_stored_tail_is_not_selected(self):
        with h5py.File(self.path, "r+") as handle:
            handle["data/demo_0"].attrs.update({"num_samples": 10, "num_observations": 11})
        records, _ = windows.build_window_index(self.path)
        self.assertEqual([row["window_start"] for row in records], [0, 5])
        with self.assertRaisesRegex(ValueError, "exceeds committed"):
            windows.build_window_index(self.path, window_length=2)

    def test_missing_committed_observation_is_rejected(self):
        with h5py.File(self.path, "r+") as handle:
            handle["data/demo_0"].attrs["num_observations"] = 12
        with self.assertRaisesRegex(ValueError, "T\\+1"):
            windows.build_window_index(self.path)

    def test_window_length_matches_execution_and_never_chunks_the_full_proposal(self):
        records, _ = windows.build_window_index(self.path, window_length=10)
        self.assertEqual(records, [])
        records, _ = windows.build_window_index(self.path, window_length=2)
        self.assertEqual([row["window_start"] for row in records], [10])
        for invalid in (0, -1, 2.5, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                windows.build_window_index(self.path, window_length=invalid)

    def test_export_is_index_only_and_cannot_overwrite_source_or_existing_index(self):
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()
        output = self.directory / "windows.jsonl"
        args = windows.Args(hdf5_path=self.path, output_path=output)
        with contextlib.redirect_stdout(io.StringIO()):
            windows.pick_action_windows(args)
            with self.assertRaises(FileExistsError):
                windows.pick_action_windows(args)
            with self.assertRaises(FileExistsError):
                windows.pick_action_windows(windows.Args(hdf5_path=self.path, output_path=self.path))
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertNotIn("image", rows[0])
        self.assertNotIn("actions", rows[0])
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
