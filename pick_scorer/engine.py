"""Optimization and evaluation; the test split is never selected implicitly."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from .cache import pair_batch
from .metrics import aggregate_pair_metrics
from .model import joint_loss, preference_loss, score, score_alignment


def init_optimizer(params):
    return {"step": jnp.asarray(0, dtype=jnp.int32),
            "m": jax.tree_util.tree_map(jnp.zeros_like, params),
            "v": jax.tree_util.tree_map(jnp.zeros_like, params)}


def _check_alignment(config, gradient_eps):
    if config.action_mode != "full":
        raise ValueError("Gradient alignment requires action_mode=full")
    # The norm floor is squared in float32 on the compiled path.
    if not np.sqrt(np.finfo(np.float32).tiny) <= gradient_eps <= np.sqrt(np.finfo(np.float32).max):
        raise ValueError("Expected gradient_eps with a positive finite float32 square")


def make_train_step(config, normalization, learning_rate=1e-4, weight_decay=1e-4,
                    grad_clip=1.0, score_penalty=0.001, *, gradient_weight=0., gradient_eps=1e-6,
                    distractor_rho=None):
    if not math.isfinite(gradient_weight) or gradient_weight < 0:
        raise ValueError("gradient_weight must be finite and nonnegative")
    if gradient_weight:
        _check_alignment(config, gradient_eps)
    if distractor_rho is not None and (not gradient_weight or not 0 <= distractor_rho <= 1):
        raise ValueError("Distractor alignment requires positive gradient_weight and rho in [0,1]")

    def step(params, optimizer, batch):
        if gradient_weight:
            (loss, aux), grads = jax.value_and_grad(joint_loss, has_aux=True)(
                params, config, normalization, batch, score_penalty, gradient_weight, gradient_eps, distractor_rho)
        else:
            loss, grads = jax.value_and_grad(preference_loss)(params, config, normalization, batch, score_penalty)
        norm = jnp.sqrt(sum(jnp.sum(value ** 2) for value in jax.tree_util.tree_leaves(grads)))
        factor = jnp.minimum(1.0, grad_clip / (norm + 1e-8))
        grads = jax.tree_util.tree_map(lambda value: value * factor, grads)
        m = jax.tree_util.tree_map(lambda previous, grad: 0.9 * previous + 0.1 * grad, optimizer["m"], grads)
        v = jax.tree_util.tree_map(lambda previous, grad: 0.999 * previous + 0.001 * grad ** 2, optimizer["v"], grads)
        count = optimizer["step"] + 1

        def update(value, first, second):
            direction = (first / (1 - 0.9 ** count)) / (jnp.sqrt(second / (1 - 0.999 ** count)) + 1e-8)
            return value - learning_rate * (direction + weight_decay * value)

        params = jax.tree_util.tree_map(update, params, m, v)
        result = params, {"step": count, "m": m, "v": v}, loss, norm
        return (*result, aux) if gradient_weight else result

    return jax.jit(step)


def make_alignment_predict(config, normalization, gradient_eps=1e-6):
    """Return per-match cosine, raw gradient norm and unit direction on the selected axes."""
    _check_alignment(config, gradient_eps)
    return jax.jit(lambda params, batch: score_alignment(params, config, normalization, batch, gradient_eps)[1:])


def make_predict(config, normalization, ablate_actions=False):
    return jax.jit(lambda params, context, mask, state, actions: score(
        params, config, normalization, context, mask, state, actions, ablate_actions=ablate_actions))


def evaluate_pairs(params, config, normalization, index, cache, batch_size=16, *,
                   ablate_actions=False, predict=None):
    if not index.pair_rows:
        raise ValueError("No preference pairs in " + index.split)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if ablate_actions and predict is not None:
        raise ValueError("Omit custom predict when ablate_actions=True so action masking is guaranteed")
    cache.require_index(index)
    predict = predict or make_predict(config, normalization, ablate_actions)
    records = []
    for start in range(0, len(index.pair_rows), batch_size):
        indices = list(range(start, min(start + batch_size, len(index.pair_rows))))
        count = len(indices)
        # Fixed shapes avoid compiling a different scorer for the last batch.
        indices += [indices[-1]] * (batch_size - count)
        batch, rows = pair_batch(index, cache, indices)
        scores = np.asarray(predict(params, batch["context"], batch["context_mask"], batch["state"], batch["actions"]))
        for i, row in enumerate(rows[:count]):
            window = index.windows[row["positive_window_id"]]
            match = index.matches[row["positive_match_id"]]
            records.append({"pair_id": row["pair_id"], "pair_type": row["pair_type"],
                            "scene_id": row["scene_id"], "target_object_id": match["scoring_object_id"],
                            "phase": window["phase"], "split_group_id": window["split_group_id"],
                            "trajectory_id": window["source_id"] + ":" + window["trajectory_id"],
                            "positive_score": float(scores[i]), "negative_score": float(scores[batch_size + i])})
            if "task_key" in row:
                records[-1]["task_key"] = row["task_key"]
    metrics = aggregate_pair_metrics(records)
    cells = [cell for targets in metrics["by_type_target"].values() for cell in targets.values()]
    metrics["macro_type_target_loss"] = math.fsum(cell["mean_loss"] for cell in cells) / len(cells)
    metrics["split"] = index.split
    metrics["ablate_actions"] = ablate_actions
    return metrics, records
