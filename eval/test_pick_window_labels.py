"""Conservative window attribution using small, real HDF5 trajectories.

Run: python -m unittest eval.test_pick_window_labels -v
No model, renderer, simulator, or recorded dataset is needed.
"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval import pick_window_labels as labels


TARGET = "milk_1"
OTHER = "ketchup_1"
CATALOG = {TARGET: "pick up the milk", OTHER: "pick up the ketchup"}


class PickWindowLabelsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.handle = h5py.File(Path(temporary.name) / "picks.hdf5", "w")
        self.addCleanup(self.handle.close)
        self.handle.attrs["config_json"] = json.dumps({"lift_height": 0.03})
        self.group = self.handle.create_group("data/demo_0")
        self.n, self.first = 15, 13
        self.group.attrs.update({
            "num_samples": self.n, "num_observations": self.n + 1,
            "status": "complete", "end_reason": "pick_complete", "pick_valid": True,
            "first_pick_observation_index": self.first,
            "pick_end_observation_index": self.first,
            "first_picked_object_id": TARGET, "actual_picked_object_id": TARGET,
            "requested_object_id": OTHER, "collection_prompt": CATALOG[OTHER],
        })
        self.group.create_dataset("object_names", data=np.asarray(
            [TARGET, OTHER], dtype=h5py.string_dtype()))
        positions = np.zeros((self.n + 1, 2, 3), dtype=float)
        positions[:, 1] = [0.4, 0.2, 0.0]
        positions[self.first:, 0, 2] = [0.05, 0.06, 0.07]
        positions[self.first:, 0, 0] = [0.0, 0.02, 0.04]
        eef = np.zeros((self.n + 1, 3), dtype=float)
        eef[:self.first + 1, 0] = np.linspace(0.17, 0.01, self.first + 1)
        eef[self.first:] = positions[self.first:, 0] + [0.01, 0.0, 0.0]
        quats = np.tile([0.0, 0.0, 0.0, 1.0], (self.n + 1, 1))
        actions = np.zeros((self.n, 7), dtype=float)
        actions[:, 6] = -1.0
        actions[self.first - 1:, 6] = 1.0
        for path, data in (
            ("actions", actions), ("obs/ee_pos", eef), ("obs/eef_quat", quats),
            ("label_evidence/object_positions", positions),
            ("label_evidence/grasp_contact", np.zeros((self.n + 1, 2), dtype=bool)),
            ("label_evidence/lift_height", positions[:, :, 2] - positions[0, :, 2]),
        ):
            self.group.create_dataset(path, data=data, maxshape=(None,) + data.shape[1:])
        self.candidates = [self.window(t, query) for query, t in enumerate((0, 5, 10))]

    @staticmethod
    def window(start, query=0, length=5):
        return {"window_start": start, "window_length": length, "policy_query_id": query,
                "collection_prompt": CATALOG[OTHER], "split_group_id": "scene/init-0",
                "trajectory_picked_object_id": TARGET, "label_status": "unreviewed"}

    def annotate(self, candidates=None, catalog=None, config=None):
        return labels.annotate_episode(
            self.group, self.candidates if candidates is None else candidates,
            CATALOG if catalog is None else catalog, config)

    def assert_abstained(self, row, reason=None):
        self.assertEqual(row["label_status"], "abstained")
        self.assertIsNone(row["window_target_object"])
        self.assertEqual(row["label_weight"], 0.0)
        self.assertTrue(row["abstain_reason"])
        if reason is not None:
            self.assertEqual(row["abstain_reason"], reason)

    def test_supported_attempt_labels_distinct_phases_without_rewriting_source(self):
        before = copy.deepcopy(self.candidates)
        rows = self.annotate()
        self.assertEqual(self.candidates, before)
        self.assertEqual([r["phase"] for r in rows], ["approach", "approach", "grasp"])
        for row in rows:
            self.assertEqual(row["label_status"], "auto_labeled")
            self.assertEqual(row["window_target_object"], TARGET)
            self.assertEqual(row["collection_prompt"], CATALOG[OTHER])
            self.assertEqual(row["split_group_id"], "scene/init-0")
            self.assertEqual(row["first_pick_observation_index"], self.first)
            self.assertGreater(row["label_weight"], 0)
            self.assertTrue(row["label_source"])
            self.assertIsNone(row["match_label"])
            self.assertIsNone(row["scoring_prompt"])
        self.assertEqual(rows[-1]["post_pick_steps_in_window"], 2)
        self.assertLessEqual(rows[-1]["label_weight"], rows[0]["label_weight"])

    def test_near_target_approach_is_pregrasp_before_contact_or_pick(self):
        row = self.annotate([self.window(7, length=3)])[0]
        self.assertEqual(row["label_status"], "auto_labeled")
        self.assertEqual(row["phase"], "pregrasp")

    def test_far_common_prefix_is_not_relabelled_with_final_object(self):
        self.group["obs/ee_pos"][:6, 0] = 0.3
        rows = self.annotate()
        for row in rows[:2]:
            self.assert_abstained(row, "outside_last_supported_attempt")
        self.assertEqual(rows[-1]["label_status"], "auto_labeled")
        self.assertEqual(rows[-1]["attempt_start"], 6)

    def test_other_contact_with_open_command_and_no_lift_only_separates_attempts(self):
        self.group["label_evidence/grasp_contact"][6, 1] = True
        rows = self.annotate()
        for row in rows[:2]:
            self.assert_abstained(row, "outside_last_supported_attempt")
        self.assertEqual(rows[-1]["label_status"], "auto_labeled")
        self.assertEqual(rows[-1]["attempt_start"], 7)

    def test_earlier_grip_of_another_object_rejects_even_the_last_attempt(self):
        self.group["actions"][2, 6] = 1.0
        self.group["label_evidence/grasp_contact"][3, 1] = True
        # Only the final query is a candidate. The conflict is outside the lookback.
        rows, audit = labels.annotate_episode_with_audit(
            self.group, [self.window(10)], CATALOG, labels.LabelConfig(max_lookback_steps=4))
        self.assert_abstained(rows[0], "multiple_grasp_targets")
        self.assertEqual(audit["other_grasps"], [
            {"object_id": OTHER, "observation_index": 3, "signal": "grasp_contact"}])

    def test_other_grasp_with_lift_still_counts_on_release_frame(self):
        self.group["label_evidence/grasp_contact"][4, 1] = True
        self.group["label_evidence/lift_height"][4, 1] = 0.04
        for row in self.annotate():
            self.assert_abstained(row, "multiple_grasp_targets")

    def test_other_co_motion_in_query_tail_rejects_all_windows_without_contact(self):
        valid = np.zeros((self.n + 2, 2), dtype=bool)
        valid[self.n + 1, 1] = True  # Uncommitted suffix is ignored.
        dataset = self.group.create_dataset("label_evidence/co_motion_valid", data=valid)
        self.assertTrue(all(row["label_status"] == "auto_labeled" for row in self.annotate()))
        dataset[self.n, 1] = True
        rows, audit = labels.annotate_episode_with_audit(self.group, self.candidates, CATALOG)
        for row in rows:
            self.assert_abstained(row, "multiple_grasp_targets")
        self.assertEqual(audit["other_grasps"], [
            {"object_id": OTHER, "observation_index": self.n, "signal": "co_motion_valid"}])

    def test_repeated_grasp_of_same_object_keeps_last_attempt(self):
        self.group["actions"][:4, 6] = 1.0
        self.group["label_evidence/grasp_contact"][3:5, 0] = True
        rows = self.annotate()
        self.assert_abstained(rows[0], "outside_last_supported_attempt")
        self.assertTrue(all(row["window_target_object"] == TARGET for row in rows[1:]))

    def test_reopen_prevents_assigning_an_earlier_attempt_to_final_object(self):
        self.group["actions"][:4, 6] = 1.0
        rows = self.annotate()
        self.assert_abstained(rows[0], "outside_last_supported_attempt")
        self.assertEqual(rows[1]["attempt_start"], 5)
        self.assertEqual(rows[1]["label_status"], "auto_labeled")

    def test_large_retreat_starts_a_new_attempt(self):
        self.group["obs/ee_pos"][6:self.first + 1, 0] = np.linspace(0.16, 0.01, 8)
        rows = self.annotate()
        for row in rows[:2]:
            self.assert_abstained(row, "outside_last_supported_attempt")
        self.assertEqual(rows[-1]["attempt_start"], 6)
        self.assertEqual(rows[-1]["label_status"], "auto_labeled")

    def test_close_competing_target_requires_abstention(self):
        self.group["label_evidence/object_positions"][:, 1] = [-0.005, 0.0, 0.0]
        row = self.annotate([self.window(0)])[0]
        self.assert_abstained(row, "target_not_distinguishable")

    def test_stationary_nearby_window_is_not_an_approach(self):
        self.group["obs/ee_pos"][:6, 0] = 0.17
        row = self.annotate([self.window(0)])[0]
        self.assert_abstained(row, "insufficient_target_directed_motion")

    def test_other_object_motion_disqualifies_only_affected_window(self):
        positions = self.group["label_evidence/object_positions"][:]
        positions[7:, 1, 1] += 0.03
        self.group["label_evidence/object_positions"][:] = positions
        rows = self.annotate()
        self.assertEqual(rows[0]["label_status"], "auto_labeled")
        self.assert_abstained(rows[1], "other_object_motion")
        self.assertEqual(rows[-1]["label_status"], "auto_labeled")

    def test_window_starting_at_first_pick_is_excluded(self):
        row = self.annotate([self.window(self.first, length=2)])[0]
        self.assert_abstained(row, "starts_after_first_pick")

    def test_contact_can_support_grasp_without_pre_event_distance_progress(self):
        self.group["obs/ee_pos"][:6, 0] = 0.17
        self.group["label_evidence/grasp_contact"][3:6, 0] = True
        row = self.annotate([self.window(0)])[0]
        self.assertEqual(row["label_status"], "auto_labeled")
        self.assertEqual(row["phase"], "grasp")

    def test_contact_free_stable_tail_accepts_rotation_in_eef_frame(self):
        self.group["obs/eef_quat"][14:] = [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]
        self.group["label_evidence/object_positions"][14:, 0] = [[0.03, -0.01, 0.06],
                                                                    [0.05, -0.01, 0.07]]
        self.group["obs/ee_pos"][14:] = [[0.03, 0.0, 0.06], [0.05, 0.0, 0.07]]
        row = self.annotate([self.window(10)])[0]
        self.assertEqual(row["label_status"], "auto_labeled")
        self.assertLess(row["evidence"]["post_pick_relative_drift"], 1e-10)

    def test_open_tail_is_rejected_even_with_lift_and_proximity(self):
        self.group["actions"][13, 6] = -1.0
        self.assert_abstained(self.annotate([self.window(10)])[0], "unsupported_post_pick_tail")

    def test_dropped_tail_is_rejected_even_if_still_near_eef(self):
        self.group["label_evidence/object_positions"][14:, 0, 2] = 0.0
        self.group["label_evidence/lift_height"][14:, 0] = 0.0
        self.assert_abstained(self.annotate([self.window(10)])[0], "unsupported_post_pick_tail")

    def test_relative_motion_in_tail_is_not_hidden_by_close_lift(self):
        self.group["label_evidence/object_positions"][14:, 0, 1] = 0.02
        self.assert_abstained(self.annotate([self.window(10)])[0], "unsupported_post_pick_tail")

    def test_legacy_metadata_and_missing_optional_lift_are_supported(self):
        del self.group.attrs["first_pick_observation_index"]
        del self.group.attrs["first_picked_object_id"]
        del self.group["label_evidence/lift_height"]
        rows = self.annotate()
        self.assertTrue(all(row["label_status"] == "auto_labeled" for row in rows))
        self.assertEqual(rows[-1]["first_pick_observation_index"], self.first)

    def test_present_invalid_first_event_does_not_fall_back_to_old_pick_end(self):
        for invalid in (-1, 0, self.n + 1):
            with self.subTest(first=invalid):
                self.group.attrs["first_pick_observation_index"] = invalid
                for row in self.annotate():
                    self.assert_abstained(row, "invalid_first_pick_event")

    def test_first_and_final_object_disagreement_abstains(self):
        self.group.attrs["first_picked_object_id"] = OTHER
        for row in self.annotate():
            self.assert_abstained(row, "invalid_first_pick_event")

    def test_picked_object_outside_instruction_catalog_abstains(self):
        for row in self.annotate(catalog={OTHER: CATALOG[OTHER]}):
            self.assert_abstained(row, "picked_object_outside_catalog")

    def test_first_pick_requires_geometric_support(self):
        self.group["label_evidence/lift_height"][self.first, 0] = 0.01
        for row in self.annotate():
            self.assert_abstained(row, "first_pick_geometry_not_supported")

    def test_uncommitted_nan_suffix_is_ignored(self):
        for path in ("actions", "obs/ee_pos", "obs/eef_quat", "label_evidence/object_positions"):
            dataset = self.group[path]
            count = len(dataset)
            dataset.resize(count + 2, axis=0)
            dataset[count:] = np.nan
        self.assertTrue(all(row["label_status"] == "auto_labeled" for row in self.annotate()))

    def test_required_evidence_must_cover_committed_prefix(self):
        for path in ("actions", "obs/ee_pos", "obs/eef_quat", "label_evidence/object_positions",
                     "label_evidence/grasp_contact", "label_evidence/lift_height"):
            with self.subTest(path=path):
                dataset = self.group[path]
                saved = dataset[:]
                dataset.resize(len(saved) - 1, axis=0)
                with self.assertRaises(ValueError):
                    self.annotate()
                dataset.resize(len(saved), axis=0)
                dataset[:] = saved

    def test_nonfinite_committed_evidence_is_rejected(self):
        for path in ("actions", "obs/ee_pos", "obs/eef_quat", "label_evidence/object_positions",
                     "label_evidence/lift_height"):
            with self.subTest(path=path):
                saved = self.group[path][0]
                self.group[path][0] = np.nan
                with self.assertRaises(ValueError):
                    self.annotate()
                self.group[path][0] = saved

    def test_invalid_quaternion_in_tail_is_rejected(self):
        self.group["obs/eef_quat"][14] = [0.0, 0.0, 0.0, 0.0]
        with self.assertRaises(ValueError):
            self.annotate([self.window(10)])

    def test_window_cannot_exceed_committed_actions(self):
        for start, length in ((-1, 5), (12, 5), (0, 0)):
            with self.subTest(start=start, length=length), self.assertRaises(ValueError):
                self.annotate([self.window(start, length=length)])

    def test_catalog_must_name_objects_in_recorded_scene(self):
        with self.assertRaises(ValueError):
            self.annotate(catalog={**CATALOG, "missing_1": "pick up missing"})

    def test_invalid_threshold_is_rejected(self):
        for changes in ({"min_target_fraction": 1.1}, {"max_lookback_steps": 2.5},
                        {"max_target_distance": np.nan}, {"max_tail_relative_drift": 0.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.annotate(config=labels.LabelConfig(**changes))


if __name__ == "__main__":
    unittest.main()
