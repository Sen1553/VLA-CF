"""Fixed-window replay tests without LIBERO, a renderer or a policy server."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import eval as evaluator
from eval.object02_fixed_replay import capture, open_scene
from eval.online_pick_guidance import OnlineEpisode


class FixedReplayTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.names = ["butter_1", "milk_1", "cream_cheese_1"]
        conditions = ["in " + name + " basket" for name in self.names]
        meta = dict(original_training=dict(suite="source", task="task"),
                    following_condition=conditions[0], conditions=conditions)
        self.spec = dict(suite="suite", task_key="suite/task", tid=1, scene="source/task", prompt="pick", spec=meta)
        state = np.array([7.])
        self.xyz = np.arange(9., dtype=float).reshape(3, 3)
        data = SimpleNamespace(body_xpos=self.xyz.copy(), body_xquat=np.ones((3, 4)), time=0.)
        sim = self.sim = Mock()
        sim.sim.data = data
        sim.env.objects_dict = dict.fromkeys(self.names)
        sim.env.obj_body_id = dict(zip(self.names, (1, 2, 0)))
        sim.robots = [SimpleNamespace(gripper=object())]
        sim.get_sim_state.return_value = state
        sim.evaluate_conditions.return_value = dict.fromkeys(conditions, False)
        sim.env._check_grasp.return_value = False

        def obs(t):
            data.body_xpos[:] = self.xyz + t
            rgb = np.zeros((256, 256, 3), np.uint8)
            rgb[-1, -1] = t + 10
            return dict(agentview_image=rgb, robot0_eye_in_hand_image=rgb + 1,
                        robot0_eef_pos=data.body_xpos[0], robot0_eef_quat=np.array([0., 0., 0., 1.]),
                        robot0_gripper_qpos=np.array([.04, -.04]), robot0_joint_pos=np.zeros(7))

        sim.step.side_effect = lambda action: (obs(sim.step.call_count - 10), 0., False, {})
        audit = OnlineEpisode("baseline", meta, state)
        audit.begin(sim, obs(0))
        log = dict(arm="baseline", status="valid", init_state_id=0, split_group_id=audit.group,
                   initial_observation_sha256=audit.initial_observation_sha256)
        steps = [dict(timestep=t + 10, action=[t + 1.] + [0.] * 5 + [-1.],
                      eef_pos=(self.xyz[0] + t + 1).tolist()) for t in range(20)]
        self.traj = dict(episode_index=0, pick_guidance=log, steps=steps)
        suite = Mock()
        suite.get_task.return_value = SimpleNamespace(problem_folder="suite", bddl_file="task", language="pick")
        suite.get_task_init_states.return_value = [state]
        main = self.main = Mock(LIBERO_DUMMY_ACTION=[0.] * 6 + [-1.], LIBERO_ENV_RESOLUTION=256)
        main.benchmark.get_benchmark_dict.return_value = {"suite": lambda: suite}
        main._get_libero_env.return_value = sim, "pick"
        main.image_tools.resize_with_pad.side_effect = lambda img, h, w: img[:h, :w]
        main.image_tools.convert_to_uint8.side_effect = lambda img: img
        main._quat2axisangle.return_value = np.zeros(3)

    def replay(self):
        with patch.object(evaluator, "main_cf", self.main, create=True), open_scene(self.spec) as env:
            return capture(env, self.spec, self.traj, [0, 10], self.names, 1e-6)

    def test_noncontiguous_windows_preserve_pre_action_inputs_and_post_action_endpoints(self):
        rows = self.replay()
        self.sim.seed.assert_called_once_with(7)
        expected = [[0.] * 6 + [-1.]] * 10 + [s["action"] for s in self.traj["steps"][:15]]
        self.assertEqual([c[0][0] for c in self.sim.step.call_args_list], expected)
        self.assertEqual(len(rows), 2)
        for t, row in zip([0, 10], rows):
            self.assertEqual(row["image"][0, 0, 0], t + 10)
            self.assertEqual(row["wrist_image"][0, 0, 0], t + 11)
            np.testing.assert_array_equal(row["actions"], expected[10 + t:15 + t])
            np.testing.assert_array_equal(row["state"], [t, t + 1, t + 2, 0., 0., 0., .04, -.04])
            np.testing.assert_array_equal(row["goals"], self.xyz[[1, 2, 0]] + t)
            np.testing.assert_array_equal(row["start_eef"], self.xyz[0] + t)
            np.testing.assert_array_equal(row["endpoint"], self.xyz[0] + t + 5)

    def test_rejects_drift_in_unselected_history_with_absolute_tolerance(self):
        self.traj["steps"][7]["eef_pos"][0] += 2e-6
        with self.assertRaisesRegex(ValueError, "EEF mismatch after action 7"):
            self.replay()
        self.sim.close.assert_called_once_with()

    def test_rejects_unpaired_reset_or_observation(self):
        for field in ("split_group_id", "initial_observation_sha256"):
            with patch.dict(self.traj["pick_guidance"], {field: "changed"}):
                with self.assertRaisesRegex(ValueError, field):
                    self.replay()
