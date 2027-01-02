"""Independent, deterministic LIBERO lookahead for the Train6 XY oracle."""

from contextlib import contextmanager
import random

import numpy as np


@contextmanager
def _preserve_rng():
    # LIBERO's seed() resets process-global NumPy state, even for a second env.
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def _finite(value, name, shape=None):
    a = np.asarray(value, dtype=float)
    if (a.ndim != 1 if shape is None else a.shape != shape) or not a.size or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}, shape={a.shape}")
    return a


def _check(expected, actual, name, step):
    actual = _finite(actual, name, expected.shape)
    error = np.max(np.abs(actual - expected))
    if error > 1e-5:
        raise ValueError(f"Oracle shadow {name} mismatch at step {step}: max error {error:.8g}")


class Shadow:
    """Replay the executed prefix to restore controller history before each lookahead."""

    def __init__(self, main, task, args, selected_conditions):
        if args.num_steps_wait != 10 or not selected_conditions:
            raise ValueError("Train6 oracle requires ten warmup steps and custom conditions")
        self.seed = args.seed
        self.dummy = main.LIBERO_DUMMY_ACTION
        with _preserve_rng():
            self.env, _ = main._get_libero_env(task, main.LIBERO_ENV_RESOLUTION, args.seed, shadow=True)
            try:
                self.env.set_success_any_conditions(selected_conditions)
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.env is not None:
            with _preserve_rng():
                self.env.close()
            self.env = None

    def endpoint(self, initial_state, prefix, obs, live_env, base_actions):
        """World XY in metres after five unguided controls, including any close.

        This estimates the full action chunk used by the 2x10 Jacobian. Only the
        live client latches guidance off when an actual close command executes.
        """
        env = self.env
        if env is None or env is live_env:
            raise ValueError("Oracle requires an independent, open shadow environment")
        initial = _finite(initial_state, "initial state")
        history = _finite(prefix, "executed prefix", (len(prefix), 7)) if len(prefix) else []
        actions = _finite(base_actions, "base actions", (5, 7))
        state = _finite(live_env.get_sim_state(), "live state").copy()
        eef = _finite(obs["robot0_eef_pos"], "live EEF", (3,)).copy()
        with _preserve_rng():
            env.seed(self.seed)
            env.reset()
            env.set_init_state(initial.copy())
            for _ in range(10):
                current, _, done, _ = env.step(self.dummy)
                if done:
                    raise ValueError("Oracle shadow terminated during warmup")
            for t, action in enumerate(history):
                current, _, done, _ = env.step(action.tolist())
                if done:
                    raise ValueError(f"Oracle shadow terminated during prefix at step {t}")
            _check(state, env.get_sim_state(), "state", len(history))
            _check(eef, current["robot0_eef_pos"], "EEF", len(history))
            for i, action in enumerate(actions):
                current, _, done, _ = env.step(action.tolist())
                if done and i < 4:
                    raise ValueError(f"Oracle shadow terminated before five controls at step {len(history) + i}")
            result = _finite(current["robot0_eef_pos"], "shadow endpoint", (3,))[:2].copy()
            _check(state, live_env.get_sim_state(), "live state after lookahead", len(history))
        return result
