"""Pick-collector contracts with real HDF5 and no simulator/model imports.

Run with: python -m unittest eval.test_collect_pick_data
"""

import dataclasses
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import collect_pick_data as collector


class FakeEnv:
    def __init__(self, done_steps=(), exception_at=None, exception_type=RuntimeError):
        self.done_steps = set(done_steps)
        self.exception_at = exception_at
        self.exception_type = exception_type
        self.step_index = 0
        self.actions = []
        self.reset_calls = 0
        self.sim = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<mujoco/>"))

    def reset(self):
        self.reset_calls += 1
        self.step_index = 0
        return {"step": 0}

    def set_init_state(self, state):
        self.initial_state = np.asarray(state).copy()
        return {"step": 0}

    def step(self, action):
        next_step = self.step_index + 1
        if next_step == self.exception_at:
            raise self.exception_type("fake environment failure")
        self.step_index = next_step
        self.actions.append(np.asarray(action).copy())
        return {"step": next_step}, next_step / 10.0, next_step in self.done_steps, {}


class FakeClient:
    def __init__(self, chunks=None, exception_on_query=None, exception_type=RuntimeError):
        self.chunks = chunks
        self.exception_on_query = exception_on_query
        self.exception_type = exception_type
        self.queries = []
        self.returned_chunks = []
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1

    def infer(self, observation):
        query_id = len(self.queries)
        self.queries.append({key: value.copy() if isinstance(value, np.ndarray) else value
                             for key, value in observation.items()})
        if query_id == self.exception_on_query:
            raise self.exception_type("fake inference failure")
        actions = (self.chunks[query_id] if self.chunks is not None
                   else np.arange(42, dtype=float).reshape(6, 7) / 100 + query_id)
        self.returned_chunks.append(np.asarray(actions).copy())
        return {"actions": actions}


class FakeReader:
    object_names = ["milk_1", "ketchup_1", "basket_1"]

    def __init__(self, grasp_schedule=None, fail_at=None, malformed_wrist_at=None):
        self.grasp_schedule = grasp_schedule or {}
        self.fail_at = fail_at
        self.malformed_wrist_at = malformed_wrist_at

    def read(self, obs):
        step = obs["step"]
        if step == self.fail_at:
            raise RuntimeError("fake observation failure")
        positions = np.asarray([[0.0, 0.0, 0.4], [0.1, 0.0, 0.6], [0.2, 0.0, 0.5]])
        grasped = np.zeros(3, dtype=bool)
        for index in self.grasp_schedule.get(step, ()):
            positions[index, 2] += 0.1
            grasped[index] = True
        eef = np.asarray([0.1, 0.0, 0.6])
        state = np.r_[eef, float(step), 0.0, 0.0, 0.04, 0.04]
        wrist_shape = (3, 2, 3) if step == self.malformed_wrist_at else (2, 2, 3)
        return {
            "image": np.full((2, 2, 3), step, dtype=np.uint8),
            "wrist_image": np.full(wrist_shape, 100 + step, dtype=np.uint8),
            "state": state,
            "states": np.asarray([step, 7.0], dtype=float),
            "robot_states": np.full(9, step, dtype=float),
            "obs/ee_states": state[:6].copy(),
            "obs/ee_pos": eef,
            "obs/ee_ori": state[3:6].copy(),
            "obs/eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0]),
            "obs/gripper_states": state[-2:].copy(),
            "obs/joint_states": np.full(7, step, dtype=float),
            "label_evidence/object_positions": positions,
            "label_evidence/object_quaternions_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
            "label_evidence/grasp_contact": grasped,
            "sim_time": np.asarray(step / 20.0),
        }


class CollectEpisodeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "collection.hdf5"
        self.handle = h5py.File(self.path, "w")
        self.addCleanup(self.handle.close)
        self.group = self.handle.create_group("data/demo_0")
        self.writer = collector.EpisodeWriter(self.group, {
            "requested_object_id": "milk_1",
            "collection_prompt": "pick up the milk",
        })
        self.args = collector.Args(num_steps_wait=2, max_steps=6, replan_steps=5,
                                   stable_steps=2, max_eef_distance=1.0)

    def run_episode(self, *, args=None, env=None, client=None, reader=None):
        self.env = env or FakeEnv()
        self.client = client or FakeClient()
        self.reader = reader or FakeReader()
        self.used_args = args or self.args
        with patch.object(collector.logging, "exception"):
            return collector.collect_episode(
                self.env, self.client, np.asarray([9.0, 8.0]), self.writer,
                self.used_args, lambda _: self.reader)

    def assert_alignment(self, actions, first_step=2):
        self.assertEqual(self.group.attrs["num_samples"], actions)
        self.assertEqual(self.group.attrs["num_observations"], actions + 1)
        self.assertEqual(self.group["actions"].shape, (actions, 7))
        for path in self.writer.observation_paths:
            self.assertEqual(len(self.group[path]), actions + 1, path)
        expected = np.arange(first_step, first_step + actions + 1)
        np.testing.assert_array_equal(self.group["image"][:, 0, 0, 0], expected)
        np.testing.assert_array_equal(self.group["wrist_image"][:, 0, 0, 0], expected + 100)
        np.testing.assert_array_equal(self.group["state"][:, 3], expected)
        np.testing.assert_array_equal(self.group["states"][:, 0], expected)

    def test_wrong_pick_stops_inside_chunk_and_preserves_terminal_observation(self):
        reason = self.run_episode(reader=FakeReader({3: (1,), 4: (1,)}))
        self.assertEqual(reason, "pick_complete")
        self.assert_alignment(2)
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "ketchup_1")
        self.assertEqual(self.group.attrs["pick_matches_prompt"], 0)
        self.assertTrue(self.group.attrs["pick_valid"])
        self.assertFalse(self.group.attrs["task_success_evaluated"])
        self.assertEqual(self.group.attrs["pick_end_observation_index"], 2)
        self.assertEqual(self.group.attrs["num_env_steps"], 2)
        self.assertEqual(len(self.env.actions), 4)  # Two warmup, two policy steps.
        np.testing.assert_array_equal(self.env.actions[:2], [collector.DUMMY_ACTION] * 2)
        np.testing.assert_array_equal(self.group["actions"][:], self.client.returned_chunks[0][:2])
        query = self.group["policy_queries/query_000000"]
        self.assertEqual(query["actions"].shape, (6, 7))
        self.assertEqual(query.attrs["executed_steps"], 2)
        self.assertEqual(query.attrs["observation_index"], 0)
        np.testing.assert_array_equal(self.group["policy_query_id"][:], [0, 0])
        np.testing.assert_array_equal(self.group["policy_query_step"][:], [0, 1])
        self.assertEqual(self.env.reset_calls, 1)
        self.assertEqual(self.client.reset_calls, 1)
        self.assertEqual(set(self.client.queries[0]), {
            "observation/image", "observation/wrist_image", "observation/state", "prompt"})
        np.testing.assert_array_equal(self.client.queries[0]["observation/state"], self.group["state"][0])
        self.assertEqual(self.group["image"].id, self.group["obs/agentview_rgb"].id)
        self.assertEqual(self.group["wrist_image"].id, self.group["obs/eye_in_hand_rgb"].id)
        self.handle.close()
        with h5py.File(self.path, "r") as reopened:
            saved = reopened["data/demo_0"]
            self.assertEqual(saved["image"].dtype, np.dtype("uint8"))
            self.assertEqual(saved["state"].shape, (3, 8))
            self.assertEqual(saved.attrs["end_reason"], "pick_complete")
            self.assertEqual(saved["object_names"].asstr()[:].tolist(), FakeReader.object_names)

    def test_correct_pick_is_distinct_from_wrong_pick(self):
        self.assertEqual(self.run_episode(reader=FakeReader({3: (0,), 4: (0,)})), "pick_complete")
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "milk_1")
        self.assertEqual(self.group.attrs["pick_matches_prompt"], 1)

    def test_unrequested_destination_is_also_a_pick(self):
        self.assertEqual(self.run_episode(reader=FakeReader({3: (2,), 4: (2,)})), "pick_complete")
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "basket_1")
        self.assertEqual(self.group.attrs["pick_matches_prompt"], 0)

    def test_timeout_keeps_all_executed_steps_and_replan_mapping(self):
        args = dataclasses.replace(self.args, max_steps=5, replan_steps=2)
        self.assertEqual(self.run_episode(args=args), "no_pick_timeout")
        self.assert_alignment(5)
        self.assertEqual(self.group.attrs["status"], "complete")
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["pick_matches_prompt"], -1)
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "")
        np.testing.assert_array_equal(self.group["policy_query_id"][:], [0, 0, 1, 1, 2])
        np.testing.assert_array_equal(self.group["policy_query_step"][:], [0, 1, 0, 1, 0])
        expected = np.concatenate([self.client.returned_chunks[0][:2],
                                   self.client.returned_chunks[1][:2],
                                   self.client.returned_chunks[2][:1]])
        np.testing.assert_array_equal(self.group["actions"][:], expected)
        for index, (observation, executed) in enumerate(((0, 2), (2, 2), (4, 1))):
            query = self.group["policy_queries/query_{:06d}".format(index)]
            self.assertEqual(query.attrs["observation_index"], observation)
            self.assertEqual(query.attrs["executed_steps"], executed)
            np.testing.assert_array_equal(self.client.queries[index]["observation/image"],
                                          self.group["image"][observation])

    def test_env_done_is_not_reported_as_a_pick(self):
        self.assertEqual(self.run_episode(env=FakeEnv(done_steps=(3,))), "env_done_before_pick")
        self.assert_alignment(1)
        self.assertTrue(self.group["dones"][0])
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["pick_matches_prompt"], -1)

    def test_pick_has_priority_when_env_done_arrives_on_the_same_step(self):
        reason = self.run_episode(env=FakeEnv(done_steps=(4,)), reader=FakeReader({3: (1,), 4: (1,)}))
        self.assertEqual(reason, "pick_complete")
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "ketchup_1")

    def test_done_during_warmup_has_no_policy_samples(self):
        self.assertEqual(self.run_episode(env=FakeEnv(done_steps=(1,))), "invalid_initial")
        self.assertEqual(self.group.attrs["num_samples"], 0)
        self.assertEqual(self.group.attrs["num_observations"], 0)
        self.assertFalse(self.client.queries)
        self.assertFalse(self.group.attrs["pick_valid"])

    def test_inference_error_keeps_the_initial_observation(self):
        self.assertEqual(self.run_episode(client=FakeClient(exception_on_query=0)), "error")
        self.assert_alignment(0)
        self.assertEqual(self.group.attrs["status"], "error")
        self.assertIn("fake inference failure", self.group.attrs["error"])
        self.assertEqual(self.group.attrs["num_env_steps"], 0)

    def test_capture_failure_after_step_does_not_commit_a_fake_transition(self):
        self.assertEqual(self.run_episode(reader=FakeReader(fail_at=3)), "error")
        self.assert_alignment(0)
        self.assertEqual(self.group.attrs["num_env_steps"], 1)
        self.assertEqual(self.group["policy_queries/query_000000"].attrs["executed_steps"], 0)
        self.assertIn("fake observation failure", self.group.attrs["error"])

    def test_partial_observation_write_is_trimmed_to_the_committed_prefix(self):
        self.assertEqual(self.run_episode(reader=FakeReader(malformed_wrist_at=3)), "error")
        self.assert_alignment(0)
        self.assertEqual(self.group.attrs["num_env_steps"], 1)
        self.assertIn("Shape changed", self.group.attrs["error"])

    def test_environment_error_preserves_completed_transitions(self):
        self.assertEqual(self.run_episode(env=FakeEnv(exception_at=4)), "error")
        self.assert_alignment(1)
        self.assertEqual(self.group.attrs["num_env_steps"], 1)

    def test_stop_on_error_reraises_after_saving_error_status(self):
        args = dataclasses.replace(self.args, stop_on_error=True)
        with self.assertRaisesRegex(RuntimeError, "fake inference failure"):
            self.run_episode(args=args, client=FakeClient(exception_on_query=0))
        self.assert_alignment(0)
        self.assertEqual(self.group.attrs["status"], "error")

    def test_keyboard_interrupt_is_persisted_then_reraised(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_episode(env=FakeEnv(exception_at=4, exception_type=KeyboardInterrupt))
        self.assert_alignment(1)
        self.assertEqual(self.group.attrs["status"], "interrupted")
        self.assertEqual(self.group.attrs["end_reason"], "interrupted")
        self.assertEqual(self.group.attrs["error"], "KeyboardInterrupt")
        self.assertFalse(self.group.attrs["pick_valid"])

    def test_ambiguous_pick_keeps_evidence_without_choosing_an_object(self):
        reason = self.run_episode(reader=FakeReader({3: (0, 1), 4: (0, 1)}))
        self.assertEqual(reason, "ambiguous_pick")
        self.assert_alignment(2)
        self.assertFalse(self.group.attrs["pick_valid"])
        self.assertEqual(self.group.attrs["actual_picked_object_id"], "")
        np.testing.assert_array_equal(self.group["label_evidence/stable_count"][-1], [2, 2, 0])

    def test_nonfinite_actions_fail_before_execution(self):
        invalid = np.zeros((2, 7))
        invalid[0, 0] = np.nan
        self.assertEqual(self.run_episode(client=FakeClient(chunks=[invalid])), "error")
        self.assert_alignment(0)
        self.assertEqual(len(self.env.actions), self.args.num_steps_wait)


class StablePickDetectorTest(unittest.TestCase):
    def setUp(self):
        self.args = collector.Args(stable_steps=2, lift_height=0.03, max_eef_distance=0.5)
        self.initial = np.asarray([[0.0, 0.0, 0.4], [0.1, 0.0, 0.7]])
        self.detector = collector.StablePickDetector(self.initial, self.args)
        self.lifted = self.initial + [0.0, 0.0, 0.1]
        self.eef = np.asarray([0.0, 0.0, 0.6])

    def test_grasp_interruption_resets_same_object_counter(self):
        self.assertIsNone(self.detector.update(self.lifted, [True, False], self.eef)[0])
        self.detector.update(self.lifted, [False, False], self.eef)
        np.testing.assert_array_equal(self.detector.counts, [0, 0])
        self.assertIsNone(self.detector.update(self.lifted, [True, False], self.eef)[0])
        reason, index, _, _ = self.detector.update(self.lifted, [True, False], self.eef)
        self.assertEqual((reason, index), ("pick_complete", 0))

    def test_switching_objects_does_not_accumulate_a_shared_counter(self):
        self.detector.update(self.lifted, [True, False], self.eef)
        reason, _, _, _ = self.detector.update(self.lifted, [False, True], self.eef)
        self.assertIsNone(reason)
        np.testing.assert_array_equal(self.detector.counts, [0, 1])

    def test_contact_lift_and_proximity_are_all_required(self):
        for positions, grasped, eef in (
            (self.initial, [True, True], self.eef),
            (self.lifted, [False, False], self.eef),
            (self.lifted, [True, True], np.asarray([9.0, 9.0, 9.0])),
        ):
            with self.subTest(positions=positions, grasped=grasped, eef=eef):
                detector = collector.StablePickDetector(self.initial, self.args)
                for _ in range(3):
                    self.assertIsNone(detector.update(positions, grasped, eef)[0])

    def test_newly_grasped_second_object_makes_a_mature_pick_ambiguous(self):
        self.detector.update(self.lifted, [True, False], self.eef)
        reason, index, _, _ = self.detector.update(self.lifted, [True, True], self.eef)
        self.assertEqual(reason, "ambiguous_pick")
        self.assertIsNone(index)
        np.testing.assert_array_equal(self.detector.counts, [2, 1])


class SimulatorReaderTest(unittest.TestCase):
    def setUp(self):
        self.args = collector.Args(resize_size=2)
        self.milk, self.basket, self.gripper = object(), object(), object()
        self.grasp_calls = []

        def check_grasp(gripper, target):
            self.grasp_calls.append((gripper, target))
            return target is self.basket

        self.body_positions = np.asarray([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        self.body_quats = np.asarray([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]])
        self.sim_state = np.asarray([7.0, 8.0])
        self.env = SimpleNamespace(
            env=SimpleNamespace(objects_dict={"milk_1": self.milk, "basket_1": self.basket},
                                obj_body_id={"milk_1": 2, "basket_1": 1},
                                _check_grasp=check_grasp),
            sim=SimpleNamespace(data=SimpleNamespace(body_xpos=self.body_positions,
                                                    body_xquat=self.body_quats, time=0.25)),
            robots=[SimpleNamespace(gripper=self.gripper)],
            get_sim_state=lambda: self.sim_state,
        )
        self.resize_calls = []

        def resize(image, height, width):
            self.resize_calls.append((image.copy(), height, width, image.flags.c_contiguous))
            return image

        self.image_tools = SimpleNamespace(resize_with_pad=resize,
                                           convert_to_uint8=lambda image: image.astype(np.uint8))

        def axisangle(quat):
            # main_cf's converter may clip its argument in place.
            quat[3] = 1.0
            return np.asarray([0.3, 0.4, 0.5])

        self.reader = collector.SimulatorReader(self.env, self.args, self.image_tools, axisangle)
        self.obs = {
            "agentview_image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
            "robot0_eye_in_hand_image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3) + 20,
            "robot0_eef_pos": np.asarray([0.1, 0.2, 0.3]),
            "robot0_eef_quat": np.asarray([0.0, 0.0, 0.0, 1.0001]),
            "robot0_gripper_qpos": np.asarray([0.02, 0.03]),
            "robot0_joint_pos": np.arange(7, dtype=float),
        }

    def test_orientation_proprio_and_oracle_evidence_keep_separate_contracts(self):
        result = self.reader.read(self.obs)
        for index, key in enumerate(("agentview_image", "robot0_eye_in_hand_image")):
            expected = self.obs[key][::-1, ::-1]
            np.testing.assert_array_equal(self.resize_calls[index][0], expected)
            self.assertEqual(self.resize_calls[index][1:], (2, 2, True))
            np.testing.assert_array_equal(result["image" if index == 0 else "wrist_image"], expected)
        np.testing.assert_allclose(result["state"], [0.1, 0.2, 0.3, 0.3, 0.4, 0.5, 0.02, 0.03])
        self.assertEqual(result["robot_states"].shape, (9,))
        np.testing.assert_array_equal(result["robot_states"][:2], self.obs["robot0_gripper_qpos"])
        np.testing.assert_array_equal(result["robot_states"][5:], self.obs["robot0_eef_quat"])
        self.assertEqual(self.obs["robot0_eef_quat"][3], 1.0001)
        self.assertEqual(result["obs/eef_quat"][3], 1.0001)
        self.assertEqual(self.reader.object_names, ["basket_1", "milk_1"])
        np.testing.assert_array_equal(result["label_evidence/object_positions"], self.body_positions[[1, 2]])
        np.testing.assert_array_equal(result["label_evidence/object_quaternions_wxyz"], self.body_quats[[1, 2]])
        np.testing.assert_array_equal(result["label_evidence/grasp_contact"], [True, False])
        self.assertEqual(self.grasp_calls, [(self.gripper, self.basket), (self.gripper, self.milk)])
        # Environment buffers may change on the next step; the capture must not.
        self.obs["robot0_eef_pos"][:] = -9
        self.obs["robot0_joint_pos"][:] = -9
        self.body_positions[:] = -9
        self.sim_state[:] = -9
        np.testing.assert_allclose(result["obs/ee_pos"], [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(result["obs/joint_states"], np.arange(7))
        np.testing.assert_allclose(result["label_evidence/object_positions"][0], [0.1, 0.2, 0.3])
        np.testing.assert_array_equal(result["states"], [7, 8])

    def test_nonfinite_object_position_is_an_error_not_no_contact(self):
        self.body_positions[1, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.reader.read(self.obs)


class RequestedObjectTest(unittest.TestCase):
    def test_controller_config_omits_live_simulator_without_mutating_source(self):
        live_sim = object()
        config = {"type": "OSC_POSE", "sim": live_sim, "kp": np.asarray([150.0, 150.0]),
                  "control_delta": np.bool_(True)}
        result = json.loads(collector._controller_config_json(SimpleNamespace(controller_config=config)))
        self.assertEqual(result, {"type": "OSC_POSE", "kp": [150.0, 150.0], "control_delta": True})
        self.assertIs(config["sim"], live_sim)

    def test_following_condition_wins_over_condition_order_and_original_goal(self):
        task = SimpleNamespace(language="pick up the second bowl")
        spec = {"following_condition": "on bowl_2 plate_1",
                "conditions": ["on bowl_1 plate_1", "on bowl_2 plate_1"],
                "original_training": {"condition": "on bowl_1 plate_1"}}
        self.assertEqual(collector._resolve_prompt(task, spec, collector.Args()),
                         (task.language, "bowl_2"))

    def test_repository_spatial_13_maps_to_bowl_2(self):
        path = Path(__file__).resolve().parents[1] / "libero/libero/conditions/metadata/libero_cf_spatial.json"
        specs = json.loads(path.read_text(encoding="utf-8"))["tasks"]
        spec = next(value for key, value in specs.items() if "/13-" in key)
        _, requested = collector._resolve_prompt(SimpleNamespace(language="test prompt"), spec, collector.Args())
        self.assertEqual(requested, "akita_black_bowl_2")

    def test_prompt_and_object_override_must_be_supplied_together(self):
        for args in (collector.Args(prompt_override="pick butter"),
                     collector.Args(requested_object_id="butter_1")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                collector._validate_args(args)
        args = collector.Args(prompt_override="pick butter", requested_object_id="butter_1")
        collector._validate_args(args)
        self.assertEqual(collector._resolve_prompt(SimpleNamespace(language="old"), {}, args),
                         ("pick butter", "butter_1"))

    def test_initial_state_selection_rejects_duplicates_and_out_of_range(self):
        self.assertEqual(collector._select_ids((), 5, 2, 2), [2, 3])
        for explicit, start, count in (((1, 1), 0, 2), ((5,), 0, 1), ((), 4, 2)):
            with self.subTest(explicit=explicit, start=start, count=count), self.assertRaises(ValueError):
                collector._select_ids(explicit, 5, start, count)


if __name__ == "__main__":
    unittest.main()
