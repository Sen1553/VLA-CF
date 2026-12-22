"""Analytic endpoint and action-space checks for Jacobian corrections."""

import json
import unittest

import numpy as np

from eval.pick_jacobian_directions import DirectionUnavailable, build_branches, score_endpoints


class DirectionTest(unittest.TestCase):
    def setUp(self):
        self.actions = np.arange(35).reshape(5, 7) / 100.
        self.actions[:, 6] = -1.1
        self.end = np.array([.1, -.2, .3])
        self.goals = self.end + [[.1, 0, .4], [0, -.2, -.1]]
        jac = np.zeros((2, 10))
        jac[0, [1, 8]] = [3, 4]
        jac[1, 5] = -2
        self.models = dict(full=jac, uniform=np.tile(np.eye(2), 5),
                           weighted=np.kron(np.arange(1, 6), np.eye(2)))

    def build(self, seed=13):
        return build_branches(self.actions, self.end, self.goals, self.models, .05, 1., seed)

    def test_order_sign_and_joint_norm(self):
        original = self.actions.copy()
        branches = self.build()
        self.assertEqual(len(branches), 10)
        np.testing.assert_array_equal(self.actions, original)
        np.testing.assert_array_equal(branches["original"], original)
        for key, values in branches.items():
            np.testing.assert_array_equal(values[:, 2:], original[:, 2:])
            self.assertAlmostEqual(np.linalg.norm(values - original), 0 if key == "original" else .05)
        delta = {name: (a - original)[:, :2].ravel() for name, a in branches.items()}
        np.testing.assert_allclose(delta["full_matched"], [0, .03, 0, 0, 0, 0, 0, 0, .04, 0])
        np.testing.assert_allclose(delta["full_alternate"], np.eye(10)[5] * .05)
        for role in ("matched", "alternate"):
            np.testing.assert_allclose(delta["reverse_" + role], -delta["full_" + role])
        np.testing.assert_allclose(delta["uniform_matched"][::2], np.repeat(.05 / np.sqrt(5), 5))
        np.testing.assert_allclose(delta["weighted_alternate"][1::2], -.05 * np.arange(1, 6) / np.sqrt(55))
        np.testing.assert_array_equal(self.build()["random"], branches["random"])
        self.assertFalse(np.array_equal(self.build(seed=14)["random"], branches["random"]))

    def test_xyz_linear_replay(self):
        # Each action component moves the corresponding axis by 10 mm per unit.
        jac = np.tile(10 * np.eye(3), 5)
        self.models = dict(full=jac, uniform=jac, weighted=jac)
        branches = self.build()
        ends = {k: self.end + jac @ (v - self.actions)[:, :3].ravel() / 1000 for k, v in branches.items()}
        report = score_endpoints(ends, self.goals, 3)
        json.dumps(report, allow_nan=False)
        for row in report.values():
            self.assertAlmostEqual(row["full"]["cosine"], 1.)
            self.assertAlmostEqual(row["reverse"]["cosine"], -1.)
            self.assertAlmostEqual(row["full"]["gain_mm"], .5 * np.sqrt(5))
            self.assertAlmostEqual(row["reverse"]["gain_mm"], -.5 * np.sqrt(5))

    def test_same_goal_and_same_command_comparisons_are_distinct(self):
        ends = {name: self.end for name in self.build()}
        ends["full_matched"] = self.end + [.003, 0., .9]
        ends["full_alternate"] = self.end + [-.004, 0., 0.]
        ends["random"] = self.end + [0., -.001, 0.]
        report = score_endpoints(ends, self.goals, 2)
        matched = report["matched"]["full"]
        self.assertAlmostEqual(matched["gain_mm"], 3.)
        self.assertAlmostEqual(matched["relative_gain_mm"], 3. + np.hypot(200, 3) - 200)
        self.assertAlmostEqual(matched["vs_swapped_mm"], 7.)
        self.assertAlmostEqual(matched["cosine"], 1.)
        self.assertIsNone(report["matched"]["weighted"]["cosine"])
        self.assertEqual(report["matched"]["random"]["vs_swapped_mm"], 0.)
        self.assertAlmostEqual(report["alternate"]["random"]["gain_mm"], 1.)

    def test_whole_window_skips_without_clipping(self):
        self.actions[0, 1] = .99
        with self.assertRaisesRegex(DirectionUnavailable, "action_bounds"):
            self.build()
        self.actions[0, 1:3] = [0., -1.001]
        with self.assertRaisesRegex(DirectionUnavailable, "action_bounds"):
            self.build()
        self.actions[0, 2] = 0.
        self.models["full"][1] = 0.
        with self.assertRaisesRegex(DirectionUnavailable, "zero_projection"):
            self.build()
        self.goals[0, :2] = self.end[:2]
        with self.assertRaisesRegex(DirectionUnavailable, "goal_at_endpoint"):
            self.build()

    def test_invalid_data(self):
        ends = {name: self.end.tolist() for name in self.build()}
        with self.assertRaises(ValueError):
            score_endpoints(ends, self.goals, 4)
        ends["random"][0] = np.nan
        with self.assertRaises(ValueError):
            score_endpoints(ends, self.goals, 2)
        self.models["uniform"] = np.ones((3, 15))
        with self.assertRaises(ValueError):
            self.build()
        self.models["uniform"] = np.full((2, 10), np.nan)
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
