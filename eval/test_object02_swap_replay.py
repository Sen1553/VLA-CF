"""No renderer or checkpoint required for the swap-branch tests."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from eval import object02_swap_replay as swap


class SwapReplayTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["butter_1", "cream_cheese_1", "tomato_sauce_1"]
        self.goals = np.array([[.15, .03, .01], [.05, -.1, .02], [.1, -.2, .03]])
        self.swapped = self.goals.copy()
        self.swapped[[0, 2], :2] = self.goals[[2, 0], :2]
        self.initial = np.arange(40, dtype=float) / 100.
        self.initial[3:6] = self.goals[0]
        self.initial[14:17] = self.goals[2]
        self.states = self.initial[None].copy()
        model = NS(get_joint_qpos_addr=lambda name: {"b": (2, 9), "t": (13, 20)}[name],
                   geom_bodyid=[0, 1, 2, 3], body_weldid=[0, 1, 2, 3])
        data = NS(qpos=np.zeros(21), ncon=1, contact=[NS(geom1=1, geom2=0)])
        env = self.env = Mock()
        env.sim = NS(model=model, data=data)
        env.env = NS(sim=env.sim, obj_body_id=dict(zip(self.ids, (1, 2, 3))),
                     objects_dict={name: NS(joints=[joint]) for name, joint in zip(self.ids, "bct")})
        env.set_init_state.side_effect = lambda state: data.qpos.__setitem__(slice(None), state[1:22])
        env.get_sim_state.side_effect = lambda: env.set_init_state.call_args[0][0].copy()
        env.evaluate_conditions.return_value = {"butter": False}
        self.spec = dict(spec=dict(conditions=["butter"]))
        self.main = Mock(LIBERO_DUMMY_ACTION=[0.] * 6 + [-1.])
        self.scene = NS(main=self.main, states=self.states, sim=env, seed=7)
        self.traj = dict(episode_index=0, steps=[
            dict(action=[i/100.] * 7, eef_pos=[i + 1.] * 3) for i in range(15)])
        self.originals = [dict(image=np.zeros((2, 2, 3), np.uint8), wrist_image=np.zeros((2, 2, 3), np.uint8),
                               state=np.zeros(8), goals=self.goals.copy(), start_eef=np.full(3, t),
                               actions=np.asarray([step["action"] for step in self.traj["steps"][t:t+5]]))
                          for t in [0, 10]]
        self.drift = None

        def step(action):
            t = env.step.call_count - 10
            return dict(robot0_eef_pos=np.full(3, float(t) + (t == self.drift))), 0., False, {}
        env.step.side_effect = step
        self.reader = Mock(object_names=self.ids[::-1])
        self.reader.read.side_effect = lambda obs: {
            "obs/ee_pos": obs["robot0_eef_pos"], "state": np.zeros(8),
            "image": np.ones((2, 2, 3), np.uint8), "wrist_image": np.full((2, 2, 3), 2, np.uint8),
            "label_evidence/object_positions": self.swapped[::-1]}

    def replay(self):
        with patch.object(swap, "capture", return_value=self.originals), \
                patch("eval.collect_pick_data.SimulatorReader", return_value=self.reader):
            return swap.capture_swap(self.scene, self.spec, self.traj, [0, 10], self.ids, 1e-5)

    def test_only_initial_xy_changed_replays_matching_history_and_two_cameras(self):
        result = self.replay()
        expected = self.initial.copy()
        expected[[3, 4, 14, 15]] = self.initial[[14, 15, 3, 4]]
        np.testing.assert_array_equal(self.env.set_init_state.call_args[0][0], expected)
        np.testing.assert_array_equal(self.states[0], self.initial)
        actions = [self.main.LIBERO_DUMMY_ACTION] * 10 + [s["action"] for s in self.traj["steps"]]
        self.assertEqual([call[0][0] for call in self.env.step.call_args_list], actions)
        self.assertEqual(len(result), 2)
        for start, case in zip([0, 10], result):
            np.testing.assert_array_equal(case["goals"], self.swapped)
            np.testing.assert_array_equal(case["endpoint"], [start + 5.] * 3)
            self.assertTrue(np.all(case["image"] == 1) and np.all(case["wrist_image"] == 2))
            self.assertFalse(case["original_image"].any() or case["original_wrist_image"].any())

    def test_history_drift_blocks_later_queries(self):
        self.drift = 7
        first, second = self.replay()
        self.assertIn("endpoint", first)
        self.assertEqual(second["skip_reason"], "swap_eef_divergence")

    def test_collisions_excluded_but_floor_is_allowed(self):
        self.env.sim.data.contact[0].geom2 = 2
        self.assertEqual(self.replay(), [dict(skip_reason="swap_contact_during_warmup")] * 2)

    def test_unchanged_heights_and_unchanged_proprio_required(self):
        self.swapped[0, 2] += .01
        self.originals[1]["state"][7] = .01
        self.assertEqual([r["skip_reason"] for r in self.replay()], ["swap_layout_drift", "swap_proprio"])

    def test_incompatible_joint_is_fatal(self):
        self.env.sim.model.get_joint_qpos_addr = lambda name: 3
        with self.assertRaisesRegex(ValueError, "free joint"):
            self.replay()


if __name__ == "__main__":
    unittest.main()
