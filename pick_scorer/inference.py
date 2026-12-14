"""Load a trained head and differentiate scores with respect to raw actions."""

import jax
import jax.numpy as jnp

from .checkpoint import load_checkpoint
from .model import ScorerConfig, action_gradient, score


class PickScorer:
    def __init__(self, checkpoint):
        params, _, self.metadata = load_checkpoint(checkpoint)
        self.params = jax.tree_util.tree_map(jnp.asarray, params)
        self.config = ScorerConfig(**self.metadata["model_config"])
        self.normalization = self.metadata["normalization"]
        self._score = jax.jit(lambda context, mask, state, actions: score(
            self.params, self.config, self.normalization, context, mask, state, actions))
        self._gradient = jax.jit(lambda context, mask, state, actions: action_gradient(
            self.params, self.config, self.normalization, context, mask, state, actions))

    def _check_shapes(self, context, mask, state, actions):
        batch = actions.shape[0]
        expected = ((batch, self.config.context_length, self.config.context_dim),
                    (batch, self.config.context_length), (batch, 8), (batch, self.config.horizon, 7))
        if tuple(value.shape for value in (context, mask, state, actions)) != expected:
            raise ValueError("Scorer input dimensions disagree with checkpoint")

    def __call__(self, context, context_mask, state, actions):
        self._check_shapes(context, context_mask, state, actions)
        return self._score(context, context_mask, state, actions)

    def action_gradient(self, context, context_mask, state, actions):
        """Differentiate each prompt's own score with respect to its raw actions."""
        self._check_shapes(context, context_mask, state, actions)
        return self._gradient(context, context_mask, state, actions)
