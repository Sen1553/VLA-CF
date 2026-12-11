"""First-pick latching and bounded query completion with real HDF5 I/O.

Run: python -m unittest eval.test_pick_query_completion -v
No model server, renderer, or simulator is required.
"""

import dataclasses
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import collect_pick_data as collector
from eval import pick_action_windows as windows
from eval.test_collect_pick_data import FakeClient, FakeEnv, FakeReader


class PickQueryCompletionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "picks.hdf5"
        self.handle = h5py.File(self.path, "w")
        self.addCleanup(self.handle.close)
        self.handle.attrs["schema_version"] = collector.SCHEMA_VERSION
        self.group = self.handle.create_group("data/demo_0")
        self.writer = collector.EpisodeWriter(self.group, {
            "requested_object_id": "milk_1", "collection_prompt": "pick up the milk",
            "scene_id": "test_scene", "split_group_id": "test_scene/initial_0",
        })
        self.args = collector.Args(num_steps_wait=2, max_steps=12, replan_steps=5,
                                   stable_steps=2, max_eef_distance=1.,
                                   enable_co_motion=False, finish_query_after_pick=True)
        self.proposal = np.arange(70, dtype=float).reshape(10, 7) / 100

    def run_episode(self, *, args=None, env=None, client=None, reader=None):
        self.env = env if env is not None else FakeEnv()
        self.client = client if client is not None else FakeClient(chunks=[self.proposal])
        # Warmup is env steps 1,2; the first event is policy observation 2.
        self.reader = reader if reader is not None else FakeReader({3: (1,), 4: (1,)})
        with patch.object(collector.logging, "exception"):
            return collector.collect_episode(
                self.env, self.client, np.asarray([9., 8.]), self.writer,
                args if args is not None else self.args, lambda _: self.reader)

    def assert_alignment(self, actions):
        self.assertEqual(self.group.attrs["num_samples"], actions)
        self.assertEqual(self.group.attrs["num_observations"], actions + 1)
        self.assertEqual(self.group.attrs["episode_end_observation_index"], actions)
        self.assertEqual(self.group["actions"].shape, (actions, 7))
        for field in self.writer.observation_paths:
            self.assertEqual(len(self.group[field]), actions + 1, field)
        for field in self.writer.transition_paths:
            self.assertEqual(len(self.group[field]), actions, field)
        np.testing.assert_array_equal(self.group["image"][:, 0, 0, 0], np.arange(2, actions + 3))
        np.testing.assert_array_equal(self.group["state"][:, 3], np.arange(2, actions + 3))

    def assert_first_pick(self, first=2, end=5, tail_reason="query_complete", *, valid=True):
        self.assertEqual(self.group.attrs["first_pick_observation_index"], first)
        self.assertEqual(self.group.attrs["first_picked_object_id"], "ketchup_1")
        self.assertEqual(self.group.attrs["first_pick_trigger"], "contact")
        self.assertEqual(self.group.attrs["post_pick_steps"], end - first)
        self.assertEqual(self.group.attrs["pick_tail_stop_reason"], tail_reason)
        self.assertEqual(self.group.attrs["pick_end_observation_index"], first if valid else -1)
        self.assertEqual(bool(self.group.attrs["pick_valid"]), valid)
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "ketchup_1" if valid else "")
        self.assertEqual(self.group.attrs["pick_trigger"], "contact" if valid else "")
        self.assertEqual(self.group.attrs["pick_matches_prompt"], 0 if valid else -1)

    def assert_query(self, query_id=0, planned=5, executed=5, start=0):
        query = self.group["policy_queries/query_{:06d}".format(query_id)]
        self.assertEqual(query.attrs["planned_execution_steps"], planned)
        self.assertEqual(query.attrs["executed_steps"], executed)
        self.assertEqual(query.attrs["observation_index"], start)
        np.testing.assert_array_equal(self.group["actions"][start:start + executed], query["actions"][:executed])
        np.testing.assert_array_equal(self.group["policy_query_id"][start:start + executed], [query_id] * executed)
        np.testing.assert_array_equal(self.group["policy_query_step"][start:start + executed], np.arange(executed))

    def test_default_remains_immediate_stop(self):
        self.assertFalse(collector.Args().finish_query_after_pick)
        reason = self.run_episode(args=dataclasses.replace(self.args, finish_query_after_pick=False))
        self.assertEqual(reason, "pick_complete")
        self.assert_alignment(2)
        self.assert_first_pick(end=2, tail_reason="immediate")
        self.assert_query(executed=2)
        self.assertEqual(len(self.client.queries), 1)
        self.assertEqual(len(self.env.actions), 4)

    def test_completes_only_planned_five_of_ten_proposed_actions(self):
        self.assertEqual(self.run_episode(), "pick_complete")
        self.assert_alignment(5)
        self.assert_first_pick()
        self.assert_query()
        self.assertEqual(self.group["policy_queries/query_000000/actions"].shape, (10, 7))
        self.assertEqual(len(self.client.queries), 1)
        self.assertEqual(len(self.env.actions), 7)
        np.testing.assert_array_equal(self.env.actions[2:], self.proposal[:5])
        self.assertEqual(self.group.attrs["status"], "complete")

    def test_first_object_survives_drop_and_later_other_object_or_ambiguity(self):
        reader = FakeReader({3: (1,), 4: (1,), 5: (0,), 6: (0,), 7: (0, 2)})
        self.assertEqual(self.run_episode(reader=reader), "pick_complete")
        self.assert_alignment(5)
        self.assert_first_pick()
        self.assertFalse(self.group["label_evidence/grasp_contact"][-1, 1])
        self.assertTrue(self.group["label_evidence/grasp_contact"][-1, 0])
        self.assertEqual(len(self.client.queries), 1)

    def test_first_event_is_recorded_before_next_tail_step(self):
        env = FakeEnv()
        original_step = env.step
        observed = []

        def step(action):
            if env.step_index == 4:
                observed.append(True)
                self.assertEqual(self.group.attrs["num_samples"], 2)
                self.assertEqual(self.group.attrs["first_pick_observation_index"], 2)
                self.assertEqual(self.group.attrs["first_picked_object_id"], "ketchup_1")
                self.assertEqual(self.group.attrs["first_pick_trigger"], "contact")
            return original_step(action)

        with patch.object(env, "step", side_effect=step):
            self.assertEqual(self.run_episode(env=env), "pick_complete")
        self.assertEqual(observed, [True])
        self.assert_first_pick()

    def test_pick_on_query_boundary_does_not_execute_extra_step(self):
        self.assertEqual(self.run_episode(reader=FakeReader({6: (1,), 7: (1,)})), "pick_complete")
        self.assert_alignment(5)
        self.assert_first_pick(first=5, end=5)
        self.assert_query()
        self.assertEqual(len(self.client.queries), 1)
        self.assertEqual(len(self.env.actions), 7)

    def test_pick_in_second_query_finishes_that_query_without_third_inference(self):
        second = self.proposal + 1
        client = FakeClient(chunks=[self.proposal, second])
        self.assertEqual(self.run_episode(client=client, reader=FakeReader({8: (1,), 9: (1,)})), "pick_complete")
        self.assert_alignment(10)
        self.assert_first_pick(first=7, end=10)
        self.assert_query()
        self.assert_query(query_id=1, start=5)
        self.assertEqual(len(client.queries), 2)

    def test_proposal_shorter_than_replan_length_stops_at_its_end(self):
        client = FakeClient(chunks=[self.proposal[:3]])
        self.assertEqual(self.run_episode(client=client), "pick_complete")
        self.assert_alignment(3)
        self.assert_first_pick(end=3)
        self.assert_query(planned=3, executed=3)
        self.assertEqual(len(client.queries), 1)

    def test_ambiguous_first_event_stops_immediately(self):
        self.assertEqual(self.run_episode(reader=FakeReader({3: (0, 1), 4: (0, 1)})), "ambiguous_pick")
        self.assert_alignment(2)
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["first_pick_observation_index"], -1)
        self.assertEqual(self.group.attrs["first_picked_object_id"], "")
        self.assert_query(executed=2)
        self.assertEqual(len(self.env.actions), 4)

    def test_done_during_tail_stops_without_padding(self):
        self.assertEqual(self.run_episode(env=FakeEnv(done_steps=(5,))), "pick_complete")
        self.assert_alignment(3)
        self.assert_first_pick(end=3, tail_reason="env_done")
        self.assert_query(executed=3)
        self.assertTrue(self.group["dones"][-1])
        self.assertEqual(len(self.client.queries), 1)

    def test_done_on_first_pick_frame_does_not_begin_tail(self):
        self.assertEqual(self.run_episode(env=FakeEnv(done_steps=(4,))), "pick_complete")
        self.assert_alignment(2)
        self.assert_first_pick(end=2, tail_reason="env_done")
        self.assert_query(executed=2)
        self.assertEqual(len(self.env.actions), 4)

    def test_max_steps_during_tail_keeps_original_plan_but_only_real_actions(self):
        self.assertEqual(self.run_episode(args=dataclasses.replace(self.args, max_steps=3)), "pick_complete")
        self.assert_alignment(3)
        self.assert_first_pick(end=3, tail_reason="max_steps")
        self.assert_query(planned=5, executed=3)
        self.assertEqual(len(self.env.actions), 5)

    def test_environment_error_preserves_first_event_but_invalidates_episode(self):
        self.assertEqual(self.run_episode(env=FakeEnv(exception_at=6)), "error")
        self.assert_alignment(3)
        self.assert_first_pick(end=3, tail_reason="error", valid=False)
        self.assert_query(executed=3)
        self.assertEqual(self.group.attrs["status"], "error")
        self.assertEqual(self.group.attrs["end_reason"], "error")

    def test_stop_on_error_reraises_after_preserving_first_event_and_prefix(self):
        with self.assertRaisesRegex(RuntimeError, "fake environment failure"):
            self.run_episode(args=dataclasses.replace(self.args, stop_on_error=True),
                             env=FakeEnv(exception_at=6))
        self.assert_alignment(3)
        self.assert_first_pick(end=3, tail_reason="error", valid=False)
        self.handle.close()
        with h5py.File(self.path, "r") as handle:
            group = handle["data/demo_0"]
            self.assertEqual(group.attrs["first_pick_observation_index"], 2)
            self.assertEqual(group.attrs["episode_end_observation_index"], 3)
            self.assertEqual(group.attrs["status"], "error")

    def test_keyboard_interrupt_preserves_first_event_and_committed_prefix(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_episode(env=FakeEnv(exception_at=6, exception_type=KeyboardInterrupt))
        self.assert_alignment(3)
        self.assert_first_pick(end=3, tail_reason="interrupted", valid=False)
        self.assert_query(executed=3)
        self.assertEqual(self.group.attrs["status"], "interrupted")

    def test_capture_failure_during_tail_keeps_only_committed_transitions(self):
        reader = FakeReader({3: (1,), 4: (1,)}, fail_at=5)
        self.assertEqual(self.run_episode(reader=reader), "error")
        self.assert_alignment(2)
        self.assert_first_pick(end=2, tail_reason="error", valid=False)
        self.assertEqual(self.group.attrs["num_env_steps"], 3)
        self.assert_query(executed=2)

    def test_partial_hdf5_append_during_tail_is_trimmed_to_committed_prefix(self):
        reader = FakeReader({3: (1,), 4: (1,)}, malformed_wrist_at=5)
        self.assertEqual(self.run_episode(reader=reader), "error")
        self.assert_alignment(2)
        self.assert_first_pick(end=2, tail_reason="error", valid=False)
        self.assertEqual(self.group.attrs["num_env_steps"], 3)
        self.assert_query(executed=2)

    def test_uncommitted_first_pick_must_not_create_first_event_metadata(self):
        reader = FakeReader({3: (1,), 4: (1,)}, malformed_wrist_at=4)
        self.assertEqual(self.run_episode(reader=reader), "error")
        self.assert_alignment(1)
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["first_pick_observation_index"], -1)
        self.assertEqual(self.group.attrs["first_picked_object_id"], "")
        self.assertEqual(self.group.attrs["first_pick_trigger"], "")
        self.assertEqual(self.group.attrs["num_env_steps"], 2)
        self.assert_query(executed=1)

    def test_no_pick_still_replans_until_max_steps(self):
        client = FakeClient(chunks=[self.proposal, self.proposal + 1])
        self.assertEqual(self.run_episode(args=dataclasses.replace(self.args, max_steps=6),
                                         reader=FakeReader(), client=client), "no_pick_timeout")
        self.assert_alignment(6)
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["first_pick_observation_index"], -1)
        self.assertEqual(len(client.queries), 2)
        self.assert_query()
        self.assert_query(query_id=1, planned=5, executed=1, start=5)

    def test_completed_tail_is_readable_as_one_unlabeled_five_step_window(self):
        self.assertEqual(self.run_episode(), "pick_complete")
        self.handle.close()
        records, counts = windows.build_window_index(self.path, window_length=5)
        self.assertEqual(counts["candidate_windows"], 1)
        self.assertEqual(records[0]["window_start"], 0)
        self.assertEqual(records[0]["trajectory_picked_object_id"], "ketchup_1")
        self.assertEqual(records[0]["label_status"], "unreviewed")
        self.assertIsNone(records[0]["match_label"])
        with h5py.File(self.path, "r") as handle:
            group = handle["data/demo_0"]
            sample = windows.load_window(group, 0, window_length=5)
            np.testing.assert_array_equal(sample["actions"], self.proposal[:5])
            np.testing.assert_array_equal(sample["state"], group["state"][0])
            np.testing.assert_array_equal(sample["image"], group["image"][0])
            np.testing.assert_array_equal(sample["wrist_image"], group["wrist_image"][0])

    def test_error_after_pick_is_excluded_from_action_window_index(self):
        self.assertEqual(self.run_episode(env=FakeEnv(exception_at=6)), "error")
        self.handle.close()
        records, counts = windows.build_window_index(self.path, window_length=5)
        self.assertEqual(records, [])
        self.assertEqual(counts["episodes_skipped"], 1)


if __name__ == "__main__":
    unittest.main()
