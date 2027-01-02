"""Train6 oracle shadow tests without MuJoCo, camera rendering or JAX."""

import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from eval.train6_oracle_shadow import Shadow


class _Env:
    """Controller output depends on an internal counter excluded from sim state."""

    def __init__(self):
        self.done_at = None
        self.close = Mock()
        self.set_success_any_conditions = Mock()

    def seed(self, seed):
        self.last_seed = seed
        np.random.seed(seed)
        random.seed(seed)

    def reset(self):
        self.count = 0
        self.steps = []

    def set_init_state(self, initial):
        self.state = initial.copy()

    def step(self, action):
        self.steps.append(action)
        self.count += 1
        self.state[:3] += self.count * np.asarray(action[:3]) / 1000
        return {"robot0_eef_pos": self.state[:3]}, 0, self.count == self.done_at, {}

    def get_sim_state(self):
        return self.state


class OracleShadowTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.env = _Env()
        self.args = SimpleNamespace(seed=7, num_steps_wait=10)
        self.dummy = [0.] * 6 + [-1.]
        self.main = SimpleNamespace(LIBERO_DUMMY_ACTION=self.dummy, LIBERO_ENV_RESOLUTION=256,
                                    _get_libero_env=Mock(return_value=(self.env, "apple")))
        self.conditions = ["on apple_1 plate_1", "on cookies_1 plate_1"]
        self.shadow = Shadow(self.main, "ood11", self.args, self.conditions)
        self.addCleanup(self.shadow.close)
        self.initial = np.array([.1, .2, .3, .4])
        self.live = _Env()
        self.live.reset()
        self.live.set_init_state(self.initial)
        self.prefix = [[1., 0., 0., 0., 0., 0., -1.]] * 5
        for cmd in [self.dummy] * 10 + self.prefix:
            self.obs = self.live.step(cmd)[0]
        self.base = np.zeros((5, 7))
        self.base[:, 1] = 1.
        self.base[1:, -1] = 1.

    def lookahead(self):
        return self.shadow.endpoint(self.initial, self.prefix, self.obs, self.live, self.base)

    def test_replay_prefix_close_in_chunk_and_repeat(self):
        self.main._get_libero_env.assert_called_once_with("ood11", 256, 7, shadow=True)
        self.env.set_success_any_conditions.assert_called_once_with(self.conditions)
        before = self.live.state.copy()
        result = self.lookahead()
        self.assertEqual(self.env.last_seed, 7)
        self.assertEqual(self.env.steps, [self.dummy] * 10 + self.prefix + self.base.tolist())
        np.testing.assert_allclose(result, [.165, .29])
        self.base[:, 1] = -1.
        np.testing.assert_allclose(self.lookahead(), [.165, .11])
        np.testing.assert_allclose(result, [.165, .29])
        np.testing.assert_array_equal(self.live.state, before)
        self.assertEqual(len(self.live.steps), 15)
        self.assertEqual(self.initial.tolist(), [.1, .2, .3, .4])
        self.shadow.close()
        self.shadow.close()
        self.env.close.assert_called_once_with()
        with self.assertRaisesRegex(ValueError, "independent"):
            self.lookahead()

    def test_first_query_has_no_prefix(self):
        self.prefix = []
        self.live.state[:] = self.initial
        np.testing.assert_allclose(self.lookahead(), [.1, .265])

    def test_state_and_ee_drift_rejected_before_lookahead(self):
        self.live.state[3] += 2e-5
        with self.assertRaisesRegex(ValueError, "state mismatch"):
            self.lookahead()
        self.assertEqual(self.env.count, 15)
        self.live.state[3] -= 2e-5
        self.obs["robot0_eef_pos"] = self.live.state[:3] + 2e-5
        with self.assertRaisesRegex(ValueError, "EEF mismatch"):
            self.lookahead()

    def test_rng_is_restored_on_success_and_failure(self):
        for n in (None, 10, 13, 18, 20):
            self.env.done_at = n
            py_state, np_state = random.getstate(), np.random.get_state()
            if n in (None, 20):
                self.lookahead()
            else:
                with self.assertRaisesRegex(ValueError, "terminated"):
                    self.lookahead()
            self.assertEqual(random.getstate(), py_state)
            np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
            self.assertEqual(np.random.get_state()[2:], np_state[2:])

    def test_reject_nonfinite_or_truncated_actions(self):
        self.base[0, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "base actions"):
            self.lookahead()
        self.base = self.base[1:]
        with self.assertRaisesRegex(ValueError, "base actions"):
            self.lookahead()
        self.prefix[0][1] = np.inf
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.lookahead()

    def test_initialization_failure_closes_shadow(self):
        env = _Env()
        env.set_success_any_conditions.side_effect = RuntimeError("conditions")
        self.main._get_libero_env.return_value = (env, "apple")
        with self.assertRaisesRegex(RuntimeError, "conditions"):
            Shadow(self.main, "ood11", self.args, self.conditions)
        env.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
