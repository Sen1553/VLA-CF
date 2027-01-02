"""CPU tests of the Train6 policy adapter, including the actual JIT flow hook."""

import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval import train6_policy
from pick_scorer import serve_guided


def query():
    return dict(image=np.zeros((224, 224, 3), np.uint8), wrist_image=np.ones((224, 224, 3), np.uint8),
                state=np.arange(8, dtype=float), prompt="pick the apple", key=np.uint32(2**32 - 1))


class Train6PolicyTests(unittest.TestCase):
    def test_both_requests_share_the_query_and_the_final_gradient_uses_the_base(self):
        calls = []

        def infer(request):
            calls.append(request)
            return dict(actions=np.full((10, 7), 8.0 if request["guidance_enabled"] else 2.0))

        def gradient(ctx, mask, state, actions):
            self.assertEqual(ctx.item(), float(np.float16(.12345)))
            self.assertTrue(mask.item())
            np.testing.assert_array_equal(state, np.zeros((1, 8)))
            return actions * 3

        encoder = SimpleNamespace(encode=lambda inputs: (np.array([[.12345]]), np.array([True])))
        scorer = SimpleNamespace(config=SimpleNamespace(state_mode="none"), action_gradient=gradient)
        with patch.object(train6_policy, "GuidedPickPolicy",
                          return_value=SimpleNamespace(infer=infer, encoder=encoder, scorer=scorer)) as ctor:
            evaluate = train6_policy.build("pi", "head")
        self.assertEqual(ctor.call_args.kwargs["strength"], 3.0)
        out = evaluate(**query())
        self.assertEqual(set(out), {"base", "guided", "gradient"})
        np.testing.assert_array_equal(out["gradient"], np.full((5, 2), 6.))
        self.assertEqual([x["guidance_enabled"] for x in calls], [False, True])
        for name in ("observation/image", "observation/wrist_image", "observation/state", "prompt"):
            np.testing.assert_array_equal(calls[0][name], calls[1][name])
        self.assertEqual([x["guidance_query_key"] for x in calls], [2**32 - 1] * 2)
        for bad in (-1, 2**32, False, None, 1.2):
            with self.assertRaisesRegex(ValueError, "key"):
                evaluate(**dict(query(), key=bad))
        with self.assertRaisesRegex(ValueError, "224"):
            evaluate(**dict(query(), image=np.zeros((32, 32, 3), np.uint8)))
        self.assertEqual(len(calls), 2)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "JAX unavailable")
    def test_jitted_observer_records_only_active_steps_and_preserves_online_actions(self):
        import jax
        import jax.numpy as jnp

        # No model weights. The stand-in expert has zero velocity and the
        # quadratic scorer has gradient = raw actions. Check every Euler step.
        class Model:
            action_horizon, action_dim = 10, 7

            def sample_actions(self, rng, obs, guidance_factory):
                guide = guidance_factory(jnp.ones((1, 769, 1)), jnp.ones((1, 769), bool))

                def step(carry):
                    x, time = carry
                    return x + .1 * guide(x, jnp.zeros_like(x), time), time - .1

                noise = jax.random.normal(rng, (1, 10, 7))
                return jax.lax.while_loop(lambda c: c[1] >= .05, step, (noise, 1.))[0]

        class Policy:
            metadata = {}
            _model = Model()

            def _input_transform(self, request):
                return {"state": request["observation/state"]}

            def _output_transform(self, request):
                return {"actions": np.asarray(request["actions"]) * .5}

            def infer(self, request):
                self._rng, rng = jax.random.split(self._rng)
                return self._output_transform(dict(actions=jax.random.normal(rng, (10, 7))))

        meta = dict(encoder=dict(config_name="pi05_libero", pool_grid=1, hidden_dim=1),
                    model_config=dict(action_mode="full", horizon=5, context_dim=1))
        encoder = SimpleNamespace(metadata=meta["encoder"], policy=Policy(),
                                  encode=lambda _: (np.ones((4, 1)), np.ones(4, bool)))
        scorer = SimpleNamespace(config=SimpleNamespace(state_mode="none"),
                                 action_gradient=lambda ctx, mask, state, raw: raw)
        modules = {"openpi.shared": SimpleNamespace(nnx_utils=SimpleNamespace(module_jit=jax.jit)),
                   "openpi.models.model": SimpleNamespace(Observation=SimpleNamespace(from_dict=lambda d: d))}
        with patch.dict(sys.modules, modules), patch.multiple(
                serve_guided, Pi05Encoder=lambda *args, **kwargs: encoder, file_sha256=lambda _: "sha",
                load_checkpoint=lambda _: (None, None, meta)), patch(
                "pick_scorer.inference.PickScorer", return_value=scorer):
            normal = train6_policy.build("pi", "head")
            observed = train6_policy.build("pi", "head", trace=True)
            s7 = train6_policy.build("pi", "head", trace=True, strength=7)
            for key in (2**32 - 1, 0):
                request = dict(query(), key=key)
                plain, out = normal(**request), observed(**request)
                stronger = s7(**request)
                np.testing.assert_allclose(stronger["base"], out["base"], atol=2e-6)
                np.testing.assert_allclose(stronger["guided"][:, :2] - out["base"][:, :2],
                                           (out["guided"][:, :2] - out["base"][:, :2]) * (7/3), atol=3e-6)
                for name in plain:
                    np.testing.assert_allclose(out[name], plain[name], atol=2e-6)
                xy = out["base"][:, :2]
                np.testing.assert_allclose(out["gradient"], xy, atol=2e-6)
                delta = .15 * xy / np.linalg.norm(xy)
                for i, grad in enumerate(out["flow_gradients"]):
                    np.testing.assert_allclose(grad, xy + i * delta, atol=2e-6)
                np.testing.assert_allclose(out["guided"][:, :2], xy + 5 * delta, atol=2e-6)
                np.testing.assert_allclose(out["guided"][:, 2:], out["base"][:, 2:], atol=2e-6)


if __name__ == "__main__":
    unittest.main()
