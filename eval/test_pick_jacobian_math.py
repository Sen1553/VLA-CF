"""Synthetic checks for signed endpoint shifts and the controller-space fits."""

import json
import unittest

import numpy as np

from eval.pick_jacobian_math import evaluate, fit_models


class JacobianMathTest(unittest.TestCase):
    def test_recover_mixed_axes_and_time_order(self):
        rng = np.random.default_rng(7)
        for dim in (2, 3):
            with self.subTest(dim=dim):
                x = rng.normal(size=(60, 5, dim)) * .02
                jac = rng.normal(size=(dim, 5 * dim))
                shift = x.reshape(len(x), -1) @ jac.T
                models, diagnostics = fit_models(x, shift)
                json.dumps(diagnostics, allow_nan=False)
                self.assertEqual(diagnostics["rank"], 5 * dim)
                np.testing.assert_allclose(models["full"], jac, atol=1e-12)
                for mat in models.values():
                    self.assertEqual(mat.shape, jac.shape)
                    self.assertEqual(mat.dtype, np.float64)

    def test_isotropic_baselines_and_ridge(self):
        x = np.eye(10).reshape(10, 5, 2)
        jac = np.hstack([gain * np.eye(2) for gain in (5, 4, 3, 2, 1)])
        for ridge in (0., .5):
            models, _ = fit_models(x, jac.T, ridge=ridge)
            for key in ("full", "weighted"):
                np.testing.assert_allclose(models[key], jac / (1 + ridge), atol=1e-14)
            np.testing.assert_allclose(models["uniform"], np.tile(np.eye(2), 5) * 3 / (1 + ridge))

    def test_invalid_training_data(self):
        x = np.eye(10).reshape(10, 5, 2)
        y = np.ones((10, 2))
        for bad_x, bad_y in [(x[:, :4], y), (x, y[:-1]), (x * np.nan, y), (x, y * np.inf)]:
            with self.assertRaises(ValueError):
                fit_models(bad_x, bad_y)
        for count in (0, 9):
            with self.assertRaisesRegex(ValueError, "rank"):
                fit_models(x[:count], y[:count], ridge=.1)
        with self.assertRaisesRegex(ValueError, "condition"):
            fit_models(x, y, max_condition=.1)
        x[0] *= 1e-7
        with self.assertRaisesRegex(ValueError, "condition"):
            fit_models(x, y, ridge=1.)
        x[0] = x[1]
        with self.assertRaisesRegex(ValueError, "rank"):
            fit_models(x, y)
        for value in (-1., np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "ridge"):
                fit_models(x, y, ridge=value)

    def test_vector_error_and_zero_directions(self):
        models = {"full": np.tile(np.eye(2), 5)}
        x = np.zeros((5, 5, 2))
        x[:4, 0, 0] = 1.
        y = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., 0.], [3., 4.]])
        report = evaluate(models, x, y, min_motion_mm=0.)["full"]
        self.assertEqual(report["count"], 5)
        self.assertEqual(report["direction_count"], 3)
        self.assertAlmostEqual(report["rmse_mm"], np.sqrt((4 + 2 + 1 + 25) / 5))
        self.assertAlmostEqual(report["mean_cosine"], 0.)
        self.assertAlmostEqual(report["median_angle_deg"], 90.)
        self.assertAlmostEqual(report["p90_angle_deg"], 162.)
        for n in (0, 1):
            result = evaluate(models, x[:n], y[:n] * 1e-5)["full"]
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["direction_count"], 0)
            self.assertIsNone(result["mean_cosine"])
            self.assertIsNone(result["median_angle_deg"])
        with self.assertRaises(ValueError):
            evaluate({"wrong": np.ones((2, 5))}, x, y)
        with self.assertRaises(ValueError):
            evaluate(models, x, y, min_motion_mm=-1.)


if __name__ == "__main__":
    unittest.main()
