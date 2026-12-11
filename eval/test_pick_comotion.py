"""Synthetic behavioral tests for contact-or-co-motion pick detection."""

import dataclasses
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval import collect_pick_data as collector
from eval.test_collect_pick_data import FakeClient, FakeEnv, FakeReader


IDENTITY_QUAT = np.asarray([0.0, 0.0, 0.0, 1.0])


class CoMotionDetectorTest(unittest.TestCase):
    def setUp(self):
        self.args = collector.Args(stable_steps=5, co_motion_steps=5,
                                   co_motion_max_relative_drift=0.005,
                                   co_motion_min_rise=0.01)
        self.initial = np.asarray([[0.0, 0.0, 0.30]])

    def detector(self, **changes):
        return collector.StablePickDetector(self.initial, dataclasses.replace(self.args, **changes))

    @staticmethod
    def rising_sample(index):
        return np.asarray([[0.0, 0.0, 0.35 + 0.004 * index]]), np.asarray([0.0, 0.0, 0.40 + 0.004 * index])

    def update(self, detector, index, *, contact=False, command=1.0, quaternion=IDENTITY_QUAT):
        positions, eef = self.rising_sample(index)
        return detector.update(positions, [contact], eef,
                               eef_quat=quaternion, gripper_command=command)

    def test_contact_free_rising_object_triggers_after_five_post_action_samples(self):
        detector = self.detector()
        for index in range(4):
            result = self.update(detector, index)
            self.assertIsNone(result[0])
            self.assertFalse(detector.co_motion_window_ready)
        reason, picked, _, _ = self.update(detector, 4)
        self.assertEqual((reason, picked, detector.trigger), ("pick_complete", 0, "co_motion"))
        self.assertTrue(detector.co_motion_window_ready)
        self.assertEqual(detector.counts[0], 0)
        self.assertEqual(detector.co_motion_counts[0], 5)
        self.assertAlmostEqual(detector.co_motion_object_rise[0], 0.016)
        self.assertAlmostEqual(detector.co_motion_eef_rise, 0.016)

    def test_open_and_zero_commands_cannot_activate_contact_free_branch(self):
        for command in (-1.0, 0.0):
            with self.subTest(command=command):
                detector = self.detector()
                for index in range(8):
                    self.assertIsNone(self.update(detector, index, command=command)[0])
                self.assertEqual(detector.co_motion_counts[0], 0)

    def test_opening_resets_consecutive_close_requirement(self):
        detector = self.detector()
        for index in range(3):
            self.assertIsNone(self.update(detector, index)[0])
        self.assertIsNone(self.update(detector, 3, command=-1)[0])
        self.assertEqual(detector.co_motion_counts[0], 0)
        for index in range(4, 8):
            self.assertIsNone(self.update(detector, index)[0])
        self.assertEqual(self.update(detector, 8)[:2], ("pick_complete", 0))

    def test_single_frame_joint_height_jump_is_not_a_sustained_pick(self):
        detector = self.detector()
        for height in (0.35, 0.35, 0.40, 0.35, 0.35):
            result = detector.update([[0, 0, height]], [False], [0, 0, height + 0.05],
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertIsNone(result[0])
        self.assertAlmostEqual(detector.co_motion_object_rise[0], 0)

    def test_already_elevated_stationary_object_does_not_trigger(self):
        detector = self.detector()
        for _ in range(8):
            result = detector.update([[0, 0, 0.4]], [False], [0, 0, 0.45],
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertIsNone(result[0])
        self.assertEqual(detector.co_motion_counts[0], 8)
        self.assertFalse(detector.co_motion_valid[0])

    def test_object_and_eef_must_both_rise_together(self):
        for stationary in ("object", "eef"):
            with self.subTest(stationary=stationary):
                detector = self.detector()
                for index in range(5):
                    positions, eef = self.rising_sample(index)
                    if stationary == "object":
                        positions[0, 2] = 0.35
                    else:
                        eef[2] = 0.4
                    result = detector.update(positions, [False], eef,
                                             eef_quat=IDENTITY_QUAT, gripper_command=1)
                    self.assertIsNone(result[0])

    def test_relative_drift_uses_euclidean_distance_not_per_axis_thresholds(self):
        detector = self.detector()
        for index in range(5):
            positions, eef = self.rising_sample(index)
            if index == 4:
                positions[0, :2] = [0.004, 0.004]
            result = detector.update(positions, [False], eef,
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertIsNone(result[0])
        self.assertGreater(detector.co_motion_relative_drift[0], 0.005)

    def test_midwindow_slip_cannot_be_hidden_by_returning_to_starting_offset(self):
        detector = self.detector()
        for index in range(5):
            positions, eef = self.rising_sample(index)
            if index == 2:
                positions[0, 0] = 0.006
            result = detector.update(positions, [False], eef,
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertIsNone(result[0])
        self.assertAlmostEqual(detector.co_motion_relative_drift[0], 0.006)

    def test_rotating_wrist_uses_each_frames_local_coordinates_and_normalizes_quaternion(self):
        detector = self.detector()
        world_offsets = []
        for index, angle in enumerate(np.linspace(0, np.pi / 2, 5)):
            eef = np.asarray([0.0, 0.0, 0.4 + 0.004 * index])
            # A rigid offset [4cm, 0, -2cm] in the moving wrist frame.
            offset = np.asarray([0.04 * np.cos(angle), 0.04 * np.sin(angle), -0.02])
            world_offsets.append(offset)
            quat = 3 * np.asarray([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])
            original_quat = quat.copy()
            result = detector.update([eef + offset], [False], eef,
                                     eef_quat=quat, gripper_command=1)
            np.testing.assert_array_equal(quat, original_quat)
            if index < 4:
                self.assertIsNone(result[0])
        self.assertGreater(np.linalg.norm(world_offsets[-1] - world_offsets[0]), 0.05)
        self.assertEqual(result[:2], ("pick_complete", 0))
        self.assertLess(detector.co_motion_relative_drift[0], 1e-12)

    def test_same_object_confirmed_by_both_branches_reports_both(self):
        detector = self.detector()
        for index in range(5):
            result = self.update(detector, index, contact=True)
        self.assertEqual(result[:2], ("pick_complete", 0))
        self.assertEqual(detector.trigger, "both")

    def test_contact_and_comotion_disagreement_is_ambiguous_and_latched(self):
        detector = collector.StablePickDetector([[-0.02, 0, 0.3], [0.02, 0, 0.3]], self.args)
        for index in range(5):
            positions = [[-0.02, 0, 0.35], [0.02, 0, 0.35 + 0.004 * index]]
            result = detector.update(positions, [True, False], [0, 0, 0.4 + 0.004 * index],
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
        self.assertEqual(result[:2], ("ambiguous_pick", None))
        self.assertEqual(detector.trigger, "")
        np.testing.assert_array_equal(detector.evidence()["contact_valid"], [True, False])
        np.testing.assert_array_equal(detector.evidence()["co_motion_valid"], [False, True])
        result = detector.update([[-0.02, 0, 0.3], [0.02, 0, 0.3]], [False, False], [0, 0, 0.4],
                                 eef_quat=IDENTITY_QUAT, gripper_command=-1)
        self.assertEqual(result[:2], ("ambiguous_pick", None))

    def test_first_object_event_survives_drop_and_later_pick_of_another_object(self):
        detector = collector.StablePickDetector([[0, 0, 0.3], [0.02, 0, 0.3]], self.args)
        for index in range(5):
            detector.update([[0, 0, 0.35 + 0.004 * index], [0.02, 0, 0.3]],
                            [False, False], [0, 0, 0.4 + 0.004 * index],
                            eef_quat=IDENTITY_QUAT, gripper_command=1)
        self.assertEqual(detector.trigger, "co_motion")
        for _ in range(6):
            result = detector.update([[0, 0, 0.3], [0.02, 0, 0.5]], [False, True], [0, 0, 0.55],
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertEqual(result[:2], ("pick_complete", 0))
            self.assertEqual(detector.trigger, "co_motion")

    def test_history_cannot_combine_two_objects_into_one_eligible_window(self):
        detector = collector.StablePickDetector([[-0.02, 0, 0.3], [0.02, 0, 0.3]], self.args)
        for index in range(5):
            z = 0.37 + 0.004 * index
            positions = [[-0.02, 0, z if index < 2 else 0.3],
                         [0.02, 0, 0.3 if index < 2 else z]]
            result = detector.update(positions, [False, False], [0, 0, 0.42 + 0.004 * index],
                                     eef_quat=IDENTITY_QUAT, gripper_command=1)
            self.assertIsNone(result[0])
        np.testing.assert_array_equal(detector.co_motion_counts, [0, 3])

    def test_disabled_fallback_preserves_contact_only_behavior(self):
        detector = self.detector(enable_co_motion=False)
        for index in range(8):
            self.assertIsNone(self.update(detector, index)[0])
        for index in range(5):
            result = self.update(detector, index + 8, contact=True, command=-1)
        self.assertEqual(result[:2], ("pick_complete", 0))
        self.assertEqual(detector.trigger, "contact")

    def test_missing_optional_inputs_keep_legacy_contact_call_usable(self):
        detector = self.detector()
        for index in range(5):
            positions, eef = self.rising_sample(index)
            result = detector.update(positions, [True], eef)
        self.assertEqual(result[:2], ("pick_complete", 0))
        self.assertEqual(detector.trigger, "contact")

    def test_invalid_configuration_is_rejected_with_the_field_name(self):
        for field, value in (("co_motion_steps", 1), ("co_motion_max_relative_drift", 0),
                             ("co_motion_min_rise", -0.01), ("co_motion_max_eef_distance", np.inf),
                             ("co_motion_min_rise", np.nan)):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                collector._validate_args(dataclasses.replace(self.args, **{field: value}))

    def test_invalid_quaternions_and_nonfinite_close_command_have_clear_errors(self):
        for quaternion in ([0, 0, 0, 0], [0, 0, 1], [0, 0, np.nan, 1], [0, 0, np.inf, 1]):
            with self.subTest(quaternion=quaternion), self.assertRaisesRegex(ValueError, "quaternion"):
                self.update(self.detector(), 0, quaternion=quaternion)
        with self.assertRaisesRegex(ValueError, "Gripper command must be finite"):
            self.update(self.detector(), 0, command=np.nan)


class CoMotionEpisodeTest(unittest.TestCase):
    def test_real_hdf5_records_trigger_and_incoming_command_evidence_with_t_plus_one_alignment(self):
        args = collector.Args(num_steps_wait=2, max_steps=10, replan_steps=10,
                              stable_steps=5, co_motion_steps=5)

        class RisingReader(FakeReader):
            def read(self, observation):
                snapshot = super().read(observation)
                policy_step = observation["step"] - args.num_steps_wait
                if policy_step:
                    # Ketchup follows the hand despite no bilateral contacts.
                    z = 0.65 + 0.004 * (policy_step - 1)
                    snapshot["label_evidence/object_positions"][1] = [0.1, 0, z]
                    eef = np.asarray([0.1, 0, z + 0.05])
                else:
                    eef = np.asarray([0.1, 0, 0.65])
                snapshot["obs/ee_pos"] = eef
                snapshot["obs/ee_states"][:3] = eef
                snapshot["state"][:3] = eef
                snapshot["robot_states"][2:5] = eef
                return snapshot

        proposal = np.zeros((10, 7))
        proposal[:, 6] = 1
        proposal[0, 6] = -1  # First elevated frame is open, then five close commands.
        env = FakeEnv()
        client = FakeClient(chunks=[proposal])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "co_motion.hdf5"
            with h5py.File(path, "w") as handle:
                group = handle.create_group("data/demo_0")
                writer = collector.EpisodeWriter(group, {
                    "collection_prompt": "pick milk", "requested_object_id": "milk_1"})
                reason = collector.collect_episode(env, client, np.asarray([0.0]), writer, args,
                                                   lambda _: RisingReader())
                self.assertEqual(reason, "pick_complete")
            with h5py.File(path, "r") as handle:
                group = handle["data/demo_0"]
                self.assertEqual(group.attrs["pick_trigger"], "co_motion")
                self.assertEqual(group.attrs["actual_picked_object_id"], "ketchup_1")
                self.assertEqual(group.attrs["pick_matches_prompt"], 0)
                self.assertEqual(group.attrs["num_samples"], 6)
                self.assertEqual(group.attrs["num_observations"], 7)
                self.assertEqual(group["image"].shape[0], 7)
                evidence = group["label_evidence"]
                for name in ("contact_valid", "co_motion_candidate_count", "co_motion_valid",
                             "co_motion_relative_drift", "co_motion_object_rise", "co_motion_eef_rise",
                             "co_motion_window_ready", "gripper_command_valid", "gripper_close_command"):
                    self.assertEqual(evidence[name].shape[0], 7, name)
                np.testing.assert_array_equal(evidence["gripper_command_valid"][:], [False] + [True] * 6)
                np.testing.assert_array_equal(evidence["gripper_close_command"][:], [False, False] + [True] * 5)
                np.testing.assert_array_equal(evidence["gripper_close_command"][1:], group["actions"][:, 6] > 0)
                np.testing.assert_array_equal(evidence["co_motion_candidate_count"][:, 1], [0, 0, 1, 2, 3, 4, 5])
                np.testing.assert_array_equal(evidence["co_motion_window_ready"][:], [False] * 5 + [True, True])
                self.assertFalse(evidence["contact_valid"][:].any())
                self.assertFalse(evidence["co_motion_valid"][:-1].any())
                np.testing.assert_array_equal(evidence["co_motion_valid"][-1], [False, True, False])
                self.assertAlmostEqual(evidence["co_motion_object_rise"][-1, 1], 0.016)
                self.assertAlmostEqual(evidence["co_motion_eef_rise"][-1], 0.016)
                self.assertEqual(group["policy_queries/query_000000/actions"].shape, (10, 7))
                self.assertEqual(group["policy_queries/query_000000"].attrs["executed_steps"], 6)
                np.testing.assert_array_equal(group["actions"][:], proposal[:6])


if __name__ == "__main__":
    unittest.main()
