"""CPU-only Train6 rollout reconstruction tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from eval import train6_capture as replay


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["apple_1", "cookies_1"]
        cond = ["on " + name + " plate_1" for name in self.ids]
        spec = dict(original_training=dict(suite="source", task="task"),
                    following_condition=cond[0], conditions=cond)
        self.spec = dict(task_key="suite/task", prompt="pick apple", scene="source/task",
                         target=self.ids[0], spec=spec)
        env = self.env = Mock()
        env.env.objects_dict = dict.fromkeys(self.ids)
        env.env.obj_body_id = {self.ids[0]: 1, self.ids[1]: 0}
        env.sim.data = SimpleNamespace(body_xpos=np.array([[0., .1, 0.], [.1, 0., 0.]]),
                                       body_xquat=np.ones((2, 4)), time=0.)
        env.env._check_grasp.return_value = False
        env.robots = [SimpleNamespace(gripper=object())]
        env.evaluate_conditions.return_value = dict.fromkeys(cond, False)
        main = Mock(LIBERO_DUMMY_ACTION=[0.] * 6 + [-1.])
        main._quat2axisangle.return_value = np.zeros(3)
        main.image_tools.resize_with_pad.side_effect = lambda img, h, w: img[:h, :w]
        main.image_tools.convert_to_uint8.side_effect = lambda img: img
        state = np.array([7.])
        self.scene = SimpleNamespace(sim=env, states=[state], seed=7, main=main, task_key=self.spec["task_key"])
        self.eef = np.zeros(3, dtype=float)
        env.reset.side_effect = lambda: self.eef.fill(0)
        env.get_sim_state.side_effect = lambda: self.eef

        def obs():
            img = np.zeros((256, 256, 3), dtype=np.uint8)
            img[-1, -1] = int(round(self.eef[0] * 1000))
            return dict(agentview_image=img, robot0_eye_in_hand_image=img + 1,
                        robot0_eef_pos=self.eef, robot0_eef_quat=np.array([0., 0., 0., 1.]),
                        robot0_gripper_qpos=np.array([.04, -.04]), robot0_joint_pos=np.zeros(7))

        def advance(action):
            self.eef[:] += np.asarray(action[:3]) / 1000
            return obs(), 0., False, {}

        env.step.side_effect = advance
        audit = replay.OnlineEpisode("guided", spec, state, guidance_stop="first_close")
        audit.begin(env, obs())
        for step in (0, 5, 10, 15):
            audit.request(step)
        audit.stop.stop_step = 16
        audit.request(17)  # Flushed queue. This query must never enter the diagnostic.
        log = dict(arm="guided", init_state_id=0, split_group_id=audit.group, guidance_stop="first_close",
                   stop_step=16, guided_steps=17, guidance_end_reason="first_close", queries=audit.queries,
                   status="valid", initial_observation_sha256=audit.initial_observation_sha256,
                   requested_object=self.ids[0])
        steps = [dict(action=[1.] + [0.] * 5 + [1. if i >= 16 else -1.], timestep=i + 10,
                      eef_pos=[(i + 1) / 1000, 0., 0.], eef_quat=[0., 0., 0., 1.],
                      gripper_qpos=[.04, -.04]) for i in range(20)]
        self.traj = dict(episode_index=0, pick_guidance=log, steps=steps, sent_prompt="pick apple")

    def capture(self, starts=(0, 10, 30)):
        return replay.capture(self.scene, self.spec, self.traj, starts, self.ids, 1e-6)

    def test_partial_close_window_and_unselected_history(self):
        rec = self.capture()
        self.assertEqual(len(rec["trace"]), 18)
        self.assertEqual(rec["close"]["step"], 17)
        self.assertAlmostEqual(rec["close"]["xy_mm"][0], 83.)
        self.assertEqual([r["step"] for r in rec["windows"]], [0, 10, 15])
        row = rec["windows"][-1]
        self.assertEqual(row["executed_steps"], 2)
        self.assertTrue(row["guidance_enabled"])
        self.assertEqual(row["guidance_query_key"], self.traj["pick_guidance"]["queries"][3]["guidance_query_key"])
        self.assertEqual(row["state"].dtype, np.float64)
        self.assertEqual(row["image"][0, 0, 0], 15)
        self.assertEqual(row["wrist_image"][0, 0, 0], 16)
        np.testing.assert_allclose(row["state"][:3], [.015, 0., 0.])
        np.testing.assert_allclose(row["start_eef"], [.015, 0., 0.])
        np.testing.assert_allclose(row["endpoint"], [.017, 0., 0.])
        np.testing.assert_allclose(row["goals"][0], [.1, 0., 0.])
        np.testing.assert_array_equal(row["actions"][:, 6], [-1., 1., 0., 0., 0.])
        self.assertEqual(self.env.step.call_count, 27)

    def test_all_queries_baseline_without_close(self):
        log = self.traj["pick_guidance"]
        log.update(arm="baseline", stop_step=None, guided_steps=0, guidance_end_reason="baseline")
        log["queries"].pop()
        for q in log["queries"]:
            q["guidance_enabled"] = False
        for s in self.traj["steps"]:
            s["action"][-1] = -1.
        rec = self.capture(None)
        self.assertIsNone(rec["close"])
        self.assertEqual([r["step"] for r in rec["windows"]], [0, 5, 10, 15])
        self.assertEqual(rec["trace"][-1]["step"], 20)
        self.assertFalse(rec["windows"][-1]["guidance_enabled"])

    def test_drift_and_wrong_query_key_rejected(self):
        self.traj["steps"][6]["gripper_qpos"][0] += 2e-6
        with self.assertRaisesRegex(ValueError, "gripper_qpos mismatch"):
            self.capture()
        self.traj["pick_guidance"]["queries"][1]["guidance_query_key"] += 1
        with self.assertRaisesRegex(ValueError, "Noise key mismatch"):
            self.capture()

    def test_each_branch_replays_same_prefix_and_stops_on_its_own_close(self):
        commands = np.zeros((5, 7), float)
        commands[:, 0] = 1.
        reverse = -commands
        reverse[1, 6] = 1.
        result = replay.replay_commands(self.scene, self.spec, self.traj, 10, self.ids, 1e-6,
                                        dict(first=commands, second=reverse))
        self.assertEqual(self.env.reset.call_count, 2)
        self.assertEqual(result["first"][0], result["second"][0])
        self.assertEqual(result["first"][0]["step"], 10)
        self.assertEqual(result["first"][-1]["step"], 15)
        self.assertEqual(result["second"][-1]["step"], 12)
        self.assertAlmostEqual(result["first"][-1]["xy_mm"][0], 85.)
        self.assertAlmostEqual(result["second"][-1]["xy_mm"][0], 92.)

    def test_only_oracle_lookahead_continues_past_first_close(self):
        commands = np.zeros((5, 7), float)
        commands[1, 6] = 1.
        result = replay.replay_commands(self.scene, self.spec, self.traj, 10, self.ids, 1e-6,
                                        dict(base=commands, guided=commands), full_base=True)
        self.assertEqual(self.env.reset.call_count, 2)
        self.assertEqual(result["base"][-1]["step"], 12)
        self.assertEqual(result["guided"][-1]["step"], 12)
        self.assertEqual(result["base_lookahead"][-1]["step"], 15)
        self.assertEqual(result["base_lookahead"][:3], result["base"])

    def test_counterfactual_requires_a_matching_starting_state(self):
        self.env.get_sim_state.side_effect = [np.zeros(4), np.ones(4)]
        cmds = np.zeros((5, 7))
        with self.assertRaisesRegex(ValueError, "does not share initial state"):
            replay.replay_commands(self.scene, self.spec, self.traj, 10, self.ids, 1e-6,
                                   dict(a=cmds, b=cmds))


if __name__ == "__main__":
    unittest.main()
