"""Exercise the Train6 oracle adapter without a pi0.5 checkpoint."""

import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pick_scorer import serve_oracle as oracle


class OraclePolicyTests(unittest.TestCase):
    def test_command_and_direction_validation(self):
        cfg = dict(seed=7, strength=3., jacobian_sha256="a"*64)
        for invalid in (dict(strength=0), dict(strength=np.nan), dict(seed=-1), dict(jacobian_sha256="x")):
            with self.assertRaises(ValueError):
                oracle.OraclePickPolicy("pi", **dict(cfg, **invalid))
        for bad in (np.ones((5, 2)), np.full((5, 2), 1e-9), np.zeros((2, 5)), np.full((5, 2), np.nan)):
            with self.assertRaisesRegex(ValueError, "oracle_raw_xy"):
                oracle._direction(bad)
        np.testing.assert_array_equal(oracle._direction(np.zeros((5, 2))), 0.)
        policy = oracle.OraclePickPolicy.__new__(oracle.OraclePickPolicy)
        for req in ({}, {"guidance_query_key": 1}, {"guidance_enabled": True}):
            with self.assertRaisesRegex(ValueError, "requires explicit"):
                policy.infer(req)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "JAX unavailable")
    def test_paired_sampling_scales_raw_xy_and_uses_last_five_flow_steps(self):
        import jax
        import jax.numpy as jnp

        scale = np.array([.25, .5, .25, .25, .25, .25, .25], np.float32)
        calls = []

        class Model:
            action_horizon, action_dim = 10, 32

            def sample_actions(self, rng, obs, guidance_factory):
                guide = guidance_factory(None, None)
                noise = jax.random.normal(rng, (1, 10, 32))

                def step(carry):
                    x, time = carry
                    return x + .1 * guide(x, jnp.zeros_like(x), time), time - .1

                return jax.lax.while_loop(lambda c: c[1] >= .05, step, (noise, 1.))[0]

        class Policy:
            _model = Model()
            metadata = {}

            def infer(self, req):
                self._input_transform(req)
                self._rng, key = jax.random.split(self._rng)
                return self._output_transform(dict(actions=jax.random.normal(key, (1, 10, 32))[0]))

            def _input_transform(self, req):
                calls.append(set(req))
                return dict(state=req["observation/state"])

            def _output_transform(self, req):
                return dict(actions=np.asarray(req["actions"])[:, :7] * scale + .125)

        encoder = SimpleNamespace(policy=Policy(), metadata=dict(checkpoint_sha256="pi", model_source_sha256={}))
        modules = {"openpi.shared": SimpleNamespace(nnx_utils=SimpleNamespace(module_jit=jax.jit)),
                   "openpi.models.model": SimpleNamespace(Observation=SimpleNamespace(from_dict=lambda d: d))}
        with patch.dict(sys.modules, modules), patch.object(oracle, "Pi05Encoder", return_value=encoder):
            policy = oracle.OraclePickPolicy("pi", seed=7, strength=3., jacobian_sha256="b" * 64)
            self.assertIsNone(policy.metadata["scorer_sha256"])
            self.assertEqual(policy.metadata["guidance"], "oracle_xy")
            self.assertEqual(policy.metadata["oracle_jacobian_sha256"], "b" * 64)
            self.assertEqual(policy.metadata["oracle_protocol"], "train6_shadow_xy_v1")
            image = np.zeros((2, 2, 3), np.uint8)
            inputs = oracle.prepare_request(dict(image=image, wrist_image=image, state=np.ones(8), prompt="pick A"))
            req = dict(inputs, guidance_query_key=2**32-1, guidance_enabled=False)
            direction = np.zeros((5, 2), np.float32)
            direction[0, 0], direction[4, 1] = .6, -.8
            base = policy.infer(req)["actions"]
            expected = np.zeros_like(base)
            raw = direction * scale[:2]
            expected[:5, :2] = (.1*5*3.) * raw / np.linalg.norm(raw) * scale[:2]
            for sign in (1., -1., 0.):
                guided = policy.infer(dict(req, guidance_enabled=True, oracle_raw_xy=direction * sign))
                np.testing.assert_allclose(guided["actions"] - base, sign * expected, atol=1e-6)
            np.testing.assert_array_equal(policy.infer(req)["actions"], base)
            self.assertFalse(np.array_equal(policy.infer(dict(req, guidance_query_key=1))["actions"], base))
            for override in (dict(oracle_raw_xy=direction), dict(guidance_enabled=True),
                             dict(guidance_query_key=False), dict(guidance_enabled=1)):
                with self.assertRaises(ValueError):
                    policy.infer(dict(req, **override))
            self.assertEqual(calls, [set(inputs)]*6)
            np.testing.assert_array_equal(jax.random.key_data(policy.policy._rng),
                                          jax.random.key_data(policy.seed_key))


if __name__ == "__main__":
    unittest.main()
