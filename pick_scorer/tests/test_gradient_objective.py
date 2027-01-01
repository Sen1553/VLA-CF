"""Numerical tests of gradient supervision on a small state-free scorer."""

import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from pick_scorer.engine import init_optimizer, make_alignment_predict, make_train_step
from pick_scorer.model import ScorerConfig, action_gradient, alignment_loss, init_params, joint_loss, preference_loss


class GradientObjectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = ScorerConfig(8, 4, width=8, heads=2, layers=1, state_mode="none")
        cls.params = init_params(cls.config, jax.random.PRNGKey(44))
        cls.norm = {"action_mean": [.03] * 7, "action_std": [.15, .6, .25, .4, .3, .2, .8]}
        rng = np.random.default_rng(14)
        cls.inputs = dict(context=jnp.asarray(rng.normal(size=(4, 4, 8)), dtype=jnp.float32),
                          context_mask=jnp.asarray([[True, True, True, False]] * 4),
                          state=jnp.zeros((4, 8)),
                          actions=jnp.asarray(rng.normal(scale=.2, size=(4, 5, 7)), dtype=jnp.float32))
        cls.preference = dict(cls.inputs, pair_weight=jnp.array([.2, .85]))
        target = rng.normal(size=(4, 5, 2))
        target /= np.linalg.norm(target, axis=(1, 2), keepdims=True)
        cls.batch = dict(cls.preference, gradient_target=jnp.asarray(target, dtype=jnp.float32),
                         gradient_mask=jnp.array([1., 0., 1., 1.]))
        cls.step = staticmethod(make_train_step(cls.config, cls.norm, gradient_weight=.3, grad_clip=1e6))
        cls.predict = staticmethod(make_alignment_predict(cls.config, cls.norm))

    def test_training_and_validation_use_raw_actions_and_same_sign_on_both_sides(self):
        raw = np.asarray(action_gradient(self.params, self.config, self.norm, **self.inputs))
        for axes in (2, 3):
            selected = raw[..., :axes]
            norms = np.linalg.norm(selected, axis=(1, 2))
            unit = selected / norms[:, None, None]
            # One positive and one negative direction should align identically.
            target = unit * np.array([1., -1., 1., -1.], dtype=np.float32)[:, None, None]
            batch = dict(self.batch, gradient_target=target)
            cosines, predicted_norms, directions = self.predict(self.params, batch)
            np.testing.assert_allclose(predicted_norms, norms, rtol=5e-5, atol=1e-6)
            np.testing.assert_allclose(directions, unit, atol=1e-5)
            np.testing.assert_allclose(cosines, [1., 0., 1., -1.], atol=1e-6)
            loss, aux = joint_loss(self.params, self.config, self.norm, batch, .001, .3, 1e-6)
            preference = preference_loss(self.params, self.config, self.norm, self.preference)
            expected = 2 * .85 / 3
            self.assertAlmostEqual(float(aux["gradient_loss"]), expected, places=6)
            self.assertAlmostEqual(float(aux["gradient_cosine"]), 1 / 3, places=6)
            self.assertAlmostEqual(float(aux["preference_loss"]), float(preference), places=6)
            self.assertAlmostEqual(float(loss), float(preference) + .3 * expected, places=6)

    def test_mixed_derivative_reaches_optimizer_and_matches_finite_difference(self):
        initial = init_optimizer(self.params)
        plain = make_train_step(self.config, self.norm, grad_clip=1e6)
        baseline = plain(self.params, initial, self.preference)
        self.assertEqual(len(baseline), 4)
        _, optimizer, total, norm, aux = self.step(self.params, initial, self.batch)
        self.assertAlmostEqual(float(total), float(baseline[2]) + .3 * float(aux["gradient_loss"]), places=5)
        self.assertTrue(0. < float(norm) < 1e6)
        # First Adam moment is 0.1 times the unmodified gradient at this clip level.
        derivative = (optimizer["m"]["action"]["w"] - baseline[1]["m"]["action"]["w"]) / (.1 * .3)
        size = float(jnp.linalg.norm(derivative))
        self.assertGreater(size, 1e-4)

        def alignment(offset):
            action = dict(self.params["action"], w=self.params["action"]["w"] + offset * derivative / size)
            cos, _, _ = self.predict(dict(self.params, action=action), self.batch)
            return float(jnp.sum(jnp.array([.2, 0., .2, .85]) * (1. - cos)) / 3.)

        difference = (alignment(1e-3) - alignment(-1e-3)) / 2e-3
        np.testing.assert_allclose(difference, size, rtol=.01, atol=1e-4)

    def test_hardest_angular_violation_and_its_weight_are_differentiable(self):
        # The first rival has lower cosine than the second but a larger margin.
        batch = dict(gradient_mask=jnp.ones(1), gradient_target=jnp.array([[[1., 0.]]]),
                     gradient_distractors=jnp.array([[[[0., 1.]], [[.8, .6]], [[jnp.nan, jnp.nan]]]]),
                     gradient_distractor_mask=jnp.array([[True, True, False]]))

        def loss(unit, data, rho):
            return alignment_loss(unit[:, 0, 0], unit, data, jnp.ones(1), rho)[0]

        unit = jnp.array([[[.6, .8]]])
        compute = jax.jit(jax.value_and_grad(loss))
        value, derivative = compute(unit, batch, .5)
        self.assertAlmostEqual(float(value), .4 * (1. + .5 + .8 - .6), places=6)
        np.testing.assert_allclose(derivative, [[[-2.1, .4]]], atol=1e-6)
        masked = dict(batch, gradient_distractor_mask=jnp.zeros((1, 3), bool))
        absolute = compute(unit, batch, None)
        for actual, expected in zip(compute(unit, masked, .5), absolute):
            np.testing.assert_array_equal(actual, expected)
        satisfied = jnp.array([[[.96, -.28]]])
        for actual, expected in zip(compute(satisfied, batch, .5), compute(satisfied, batch, None)):
            np.testing.assert_array_equal(actual, expected)

    def test_layout_mixes_only_alignment_with_same_relative_rule_and_unit_weights(self):
        _, _, unit = self.predict(self.params, self.batch)
        orig = dict(self.batch, gradient_distractors=unit[:, None], gradient_distractor_mask=jnp.ones((4, 1)))
        layout = {key: value[:2] for key, value in self.inputs.items()}
        layout.update(actions=-layout["actions"], gradient_target=self.batch["gradient_target"][:2],
                      gradient_mask=jnp.ones(2))
        _, _, layout_unit = self.predict(self.params, layout)
        layout.update(gradient_distractors=layout_unit[:, None], gradient_distractor_mask=jnp.ones((2, 1)))

        def reference(data, weights):
            cos, _, _ = self.predict(self.params, data)
            # For a rival equal to the unit gradient, s_j = 1 and d_i dot d_j = s_i.
            return float(jnp.sum(data["gradient_mask"] * weights * (1. - cos) * (1. + 1.5 * (1. - cos)))
                         / jnp.sum(data["gradient_mask"]))

        original = reference(orig, jnp.array([.2, .85, .2, .85]))
        augmented = reference(layout, jnp.ones(2))
        combined = dict(orig, layout=layout, layout_fraction=.25)
        loss, aux = joint_loss(self.params, self.config, self.norm, combined, .001, .3, 1e-6, .5)
        expected = .75 * original + .25 * augmented
        preference = preference_loss(self.params, self.config, self.norm, self.preference)
        self.assertAlmostEqual(float(aux["layout_loss"]), augmented, places=5)
        self.assertAlmostEqual(float(aux["gradient_loss"]), expected, places=5)
        self.assertEqual(float(aux["gradient_count"]), 3.)
        self.assertAlmostEqual(float(aux["layout_cosine"]), float(self.predict(self.params, layout)[0].mean()),
                               places=5)
        self.assertAlmostEqual(float(loss), float(preference) + .3 * expected, places=5)

    def test_all_masked_batch_preserves_preference_and_zero_derivative_is_finite(self):
        batch = dict(self.batch, gradient_target=jnp.full((4, 5, 2), jnp.nan), gradient_mask=jnp.zeros(4))
        _, _, total, norm, aux = self.step(self.params, init_optimizer(self.params), batch)
        self.assertTrue(np.isfinite(norm))
        self.assertAlmostEqual(float(total), float(preference_loss(
            self.params, self.config, self.norm, self.preference)), places=5)
        for key in ("gradient_count", "gradient_loss", "gradient_cosine"):
            self.assertEqual(float(aux[key]), 0.)
        params = dict(self.params, output=dict(self.params["output"], w=jnp.zeros_like(self.params["output"]["w"])))
        cosine, norms, unit = self.predict(params, self.batch)
        for values in (cosine, norms, unit):
            np.testing.assert_array_equal(values, np.zeros_like(values))
        _, _, _, norm, aux = self.step(params, init_optimizer(params), self.batch)
        self.assertTrue(np.isfinite(norm))
        self.assertEqual(float(aux["gradient_count"]), 3.)

    def test_bad_settings_and_shapes(self):
        ablated = dataclasses.replace(self.config, action_mode="none")
        with self.assertRaisesRegex(ValueError, "action_mode"):
            make_train_step(ablated, self.norm, gradient_weight=.1)
        with self.assertRaisesRegex(ValueError, "gradient_weight"):
            make_train_step(self.config, self.norm, gradient_weight=-.1)
        with self.assertRaisesRegex(ValueError, "gradient_eps"):
            make_alignment_predict(self.config, self.norm, gradient_eps=0.)
        with self.assertRaisesRegex(ValueError, "gradient_mask"):
            self.predict(self.params, dict(self.batch, gradient_mask=jnp.zeros((4, 1))))
        with self.assertRaisesRegex(ValueError, "gradient_target"):
            self.predict(self.params, dict(self.batch, gradient_target=jnp.zeros((4, 5, 7))))


if __name__ == "__main__":
    unittest.main()
