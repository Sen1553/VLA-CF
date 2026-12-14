"""CPU tests of the OpenPI adapter's action units, scope and integration sign."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from pick_scorer import serve_guided
from pick_scorer.serve_guided import _action_transform, _flow_direction


class GuidanceTests(unittest.TestCase):
    def test_supplied_preferences_are_still_verified(self):
        with patch.multiple(serve_guided, file_sha256=lambda _: "hash",
                            preference_fingerprint=lambda _: "wrong",
                            load_checkpoint=lambda _: (None, None, {"preferences_fingerprint": "original"})):
            with self.assertRaisesRegex(ValueError, "preference indices"):
                serve_guided.GuidedPickPolicy(".", ".", ".")

    def test_output_map_checks_state_independence_and_per_axis_scaling(self):
        scale = np.linspace(0.25, 1, 7, dtype=np.float32)
        offset, actual = _action_transform(lambda d: {"actions": d["actions"][:, :7] * scale - 0.25}, 10, 32)
        np.testing.assert_allclose(offset, -0.25)
        np.testing.assert_allclose(actual, np.tile(scale, (10, 1)))
        with self.assertRaisesRegex(ValueError, "state-independent"):
            _action_transform(lambda d: {"actions": d["actions"][:, :7] + d["state"][:7]}, 10, 32)
        with self.assertRaisesRegex(ValueError, "per-axis"):
            _action_transform(lambda d: {"actions": d["actions"][:, :7][:, ::-1]}, 10, 32)

    def test_clean_estimate_chain_rule_schedule_and_reverse_euler_sign(self):
        x = jnp.full((1, 10, 32), 0.2)
        v = jnp.full_like(x, 0.4)
        scale = jnp.full((10, 7), 0.5)

        @jax.jit
        def direction(t):
            return _flow_direction(x, v, t, gradient=lambda raw: raw, offset=scale / 5,
                                   scale=scale, strength=0.2, max_time=0.5)

        np.testing.assert_array_equal(direction(0.6), np.zeros_like(x))
        # t=.5 gives a zero clean estimate. Raw actions are .1, so the
        # normalized gradient is .05, and the correction is .01 per XYZ.
        expected = np.zeros(x.shape, np.float32)
        expected[:, :5, :3] = 0.01
        np.testing.assert_allclose(direction(0.5), expected, atol=1e-7)
        dt = -0.1
        np.testing.assert_allclose(x + dt * (v - direction(0.5)) - (x + dt * v),
                                   -dt * expected, atol=1e-7)

    def test_zero_gradient_and_large_gradient_are_bounded_per_observation(self):
        x = jnp.zeros((2, 10, 32))
        output = _flow_direction(x, x, 0.1, gradient=lambda raw: raw.at[1].set(500),
                                 offset=jnp.zeros((10, 7)), scale=jnp.ones((10, 7)),
                                 strength=0.1, max_time=0.5)
        np.testing.assert_allclose(np.linalg.norm(np.asarray(output).reshape(2, -1), axis=1), [0, 0.1])

    def test_paired_noise_and_prompt_switch_through_jitted_adapter(self):
        # Stand-ins for NNX, the policy and scorer. Exercise actual pooling,
        # branch selection, RNG handling and action-space conversion.
        encoded = []
        metadata = {"encoder": dict(config_name="pi05_libero", pool_grid=1, hidden_dim=1),
                    "model_config": dict(action_mode="full", horizon=5, context_dim=1),
                    "preferences_fingerprint": "index"}

        class Model:
            action_horizon, action_dim = 10, 32

            def sample_actions(self, rng, obs, guidance_factory):
                x = jax.random.normal(rng, (1, 10, 32))
                guide = guidance_factory(jnp.full((1, 769, 1), obs["target"][0]), jnp.ones((1, 769), bool))
                return x + 0.1 * guide(x, jnp.zeros_like(x), 0.5)

        class Policy:
            _model = Model()
            metadata = {"model_backend": "jax"}

            def infer(self, request):
                self._rng, rng = jax.random.split(self._rng)
                return self._output_transform({"actions": jax.random.normal(rng, (1, 10, 32))[0]})

            def _output_transform(self, request):
                return {"actions": np.asarray(request["actions"][:, :7])}

            def _input_transform(self, request):
                encoded.append(request["prompt"])
                value = {"pick A": 0.125, "pick B": -0.0625}.get(request["prompt"], 0.0)
                return {"target": value, "state": request["observation/state"]}

        def encoder(*args, **kwargs):
            # No separate encoding path is available to the adapter.
            return SimpleNamespace(policy=Policy(), metadata=metadata["encoder"])

        def gradient(context, mask, state, raw):
            return jnp.full_like(raw, context[0, -1, 0])

        scorer = SimpleNamespace(config=SimpleNamespace(state_mode="none"), metadata=metadata,
                                 action_gradient=gradient)
        modules = {"openpi.shared": SimpleNamespace(nnx_utils=SimpleNamespace(module_jit=jax.jit)),
                   "openpi.models.model": SimpleNamespace(Observation=SimpleNamespace(from_dict=lambda d: d))}
        request = {"observation/image": np.zeros((2, 2, 3), np.uint8),
                   "observation/wrist_image": np.zeros((2, 2, 3), np.uint8),
                   "observation/state": np.zeros(8, np.float32), "guidance_query_key": 2**32 - 1, "prompt": "pick A"}
        with patch.dict(sys.modules, modules), patch.multiple(
                serve_guided, Pi05Encoder=encoder, file_sha256=lambda _: "hash",
                preference_fingerprint=lambda _: "index", load_checkpoint=lambda _: (None, None, metadata)
        ), patch("pick_scorer.inference.PickScorer", return_value=scorer):
            baseline = serve_guided.GuidedPickPolicy(".", ".", ".", strength=0)
            guided = serve_guided.GuidedPickPolicy(None, ".", ".", strength=0.1)
            self.assertEqual(guided.metadata["guidance"], "direct_xyz")
            self.assertNotIn("guidance_prompts", guided.metadata)
            x = baseline.infer(request)["actions"]
            a = guided.infer(request)["actions"]
            b = guided.infer(dict(request, prompt="pick B"))["actions"]
            c = guided.infer(dict(request, prompt="please pick C"))["actions"]
            self.assertEqual(encoded, ["pick A", "pick B", "please pick C"])
            # Independent scores need not induce opposite, equal-size gradients.
            np.testing.assert_allclose((a - x)[:5, :3], 0.00125, atol=3e-7)
            np.testing.assert_allclose((b - x)[:5, :3], -0.000625, atol=3e-7)
            np.testing.assert_array_equal(c, x)
            ordinary = dict(request)
            ordinary.pop("guidance_query_key")
            self.assertEqual(guided.infer(ordinary)["actions"].shape, (10, 7))
            with self.assertRaisesRegex(ValueError, "nonempty"):
                guided.infer(dict(ordinary, prompt="    "))
            self.assertFalse(np.array_equal(baseline.infer(dict(request, guidance_query_key=0))["actions"], x))
            np.testing.assert_array_equal(baseline.infer(request)["actions"], x)
            with self.assertRaisesRegex(ValueError, "per-query"):
                guided.infer(dict(request, guidance_query_key=None))


if __name__ == "__main__":
    unittest.main()
