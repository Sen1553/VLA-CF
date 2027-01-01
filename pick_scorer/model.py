"""Small JAX action scorer over frozen pi0.5 prefix features.

Only the head parameters below are optimized. Raw controller actions stay on
the differentiable path, including their saved training-set normalization.
"""

import dataclasses
import math

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class ScorerConfig:
    context_dim: int
    context_length: int
    horizon: int = 5
    width: int = 128
    heads: int = 4
    layers: int = 2
    action_mode: str = "full"
    state_mode: str = "full"

    def validate(self):
        if any(type(value) is not int or value < 1 for value in (
                self.context_dim, self.context_length, self.horizon, self.width, self.heads, self.layers)):
            raise ValueError("Scorer dimensions must be positive integers")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        for name in ("action_mode", "state_mode"):
            if getattr(self, name) not in ("full", "none"):
                raise ValueError(name + " must be full or none")


def init_params(config, key):
    config.validate()
    keys = iter(jax.random.split(key, 6 + 8 * config.layers))

    def dense(n, m):
        return {"w": jax.random.normal(next(keys), (n, m)) / math.sqrt(n), "b": jnp.zeros((m,))}

    width = config.width
    params = {"context": dense(config.context_dim, width)}
    if config.state_mode == "full":
        params["state"] = dense(8, width)
    else:
        next(keys)  # Keep all shared weights identical across ablations for the same seed.
    params.update(action=dense(7, width), output_hidden=dense(width, width), output=dense(width, 1),
                  context_position=jax.random.normal(next(keys), (config.context_length, width)) * 0.01,
                  action_position=_position(config.horizon, width), blocks=[])
    for _ in range(config.layers):
        params["blocks"].append({"self_qkv": dense(width, 3 * width), "self_out": dense(width, width),
                                 "cross_q": dense(width, width), "cross_k": dense(width, width),
                                 "cross_v": dense(width, width), "cross_out": dense(width, width),
                                 "ff_in": dense(width, 2 * width), "ff_out": dense(2 * width, width)})
    return params


def _position(length, width):
    indices = jnp.arange(width)
    angle = jnp.arange(length)[:, None] / (10000.0 ** ((indices // 2) * 2 / width))
    return jnp.where(indices % 2 == 0, jnp.sin(angle), jnp.cos(angle))


def _dense(params, value):
    return value @ params["w"] + params["b"]


def _norm(value):
    return (value - value.mean(-1, keepdims=True)) * jax.lax.rsqrt(value.var(-1, keepdims=True) + 1e-5)


def _attention(q, k, v, heads, mask=None):
    def split(value):
        return value.reshape(value.shape[0], value.shape[1], heads, -1).transpose(0, 2, 1, 3)
    q, k, v = split(q), split(k), split(v)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(q.shape[-1])
    if mask is not None:
        logits = jnp.where(mask[:, None, None, :], logits, -1e9)
    result = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), v)
    return result.transpose(0, 2, 1, 3).reshape(result.shape[0], result.shape[2], -1)


def score(params, config, normalization, context, context_mask, state, actions, *, ablate_actions=False):
    """Return uncalibrated scalar scores [B]; inputs/actions remain differentiable.

    actions: raw executed controller commands [B,H,7], not pi0.5 flow-space
    noise. This first version trains clean-action preferences, not a noisy-time
    reward model. Do not insert its gradient into flow space without the
    appropriate denoising estimate and action-coordinate chain rule.
    """
    action = (actions - jnp.asarray(normalization["action_mean"])) / jnp.asarray(normalization["action_std"])
    if config.action_mode == "none" or ablate_actions:
        action = jnp.zeros_like(action)
    ctx = _norm(_dense(params["context"], context)) + params["context_position"]
    ctx = jnp.where(context_mask[..., None], ctx, 0)
    x = _dense(params["action"], action) + params["action_position"]
    if config.state_mode == "full":
        state = (state - jnp.asarray(normalization["state_mean"])) / jnp.asarray(normalization["state_std"])
        x = x + _dense(params["state"], state)[:, None, :]
    for block in params["blocks"]:
        q, k, v = jnp.split(_dense(block["self_qkv"], _norm(x)), 3, axis=-1)
        x = x + _dense(block["self_out"], _attention(q, k, v, config.heads))
        attended = _attention(_dense(block["cross_q"], _norm(x)), _dense(block["cross_k"], ctx),
                              _dense(block["cross_v"], ctx), config.heads, context_mask)
        x = x + _dense(block["cross_out"], attended)
        x = x + _dense(block["ff_out"], jax.nn.gelu(_dense(block["ff_in"], _norm(x))))
    pooled = _norm(x).mean(axis=1)
    return _dense(params["output"], jax.nn.gelu(_dense(params["output_hidden"], pooled)))[:, 0]


def preference_loss(params, config, normalization, batch, score_penalty=0.001):
    values = score(params, config, normalization, **{key: batch[key] for key in (
        "context", "context_mask", "state", "actions")})
    return _paired_loss(values, batch["pair_weight"], score_penalty)


def _paired_loss(values, pair_weight, score_penalty):
    positive, negative = jnp.split(values, 2)
    # Class/type balancing happens in the sampler, not via the raw pair counts.
    # Divide by batch size so a uniform batch of low-confidence grasp windows
    # retains its lower weight instead of canceling it by weight normalization.
    loss = jnp.mean(pair_weight * jax.nn.softplus(-(positive - negative)))
    return loss + score_penalty * jnp.mean(values ** 2)


def score_alignment(params, config, normalization, batch, gradient_eps=1e-6):
    """Score and compare each raw-action derivative with its own unit label.

    The scorer never mixes examples. Differentiating the sum gives a separate
    derivative for every row, including the negative side of each preference.
    A negative score should increase when its action moves toward its prompt.
    """
    if config.action_mode != "full":
        raise ValueError("Gradient alignment requires action_mode=full")
    actions = batch["actions"]
    target = batch["gradient_target"]
    if (target.ndim != 3 or target.shape[:2] != actions.shape[:2]
            or target.shape[-1] not in (2, 3)):
        raise ValueError("Expected gradient_target with shape [N, horizon, 2 or 3]")
    if "gradient_mask" in batch:
        mask = batch["gradient_mask"]
        if mask.shape != (actions.shape[0],):
            raise ValueError("Expected gradient_mask with shape [N]")
        target = jnp.where(mask[:, None, None] == 1, target, 0.)

    def independent_scores(candidate):
        values = score(params, config, normalization, batch["context"], batch["context_mask"],
                       batch["state"], candidate)
        return values.sum(), values

    # Keep the mixed parameter/action derivative for the outer training grad.
    gradient, values = jax.grad(independent_scores, has_aux=True)(actions)
    selected = gradient[..., :target.shape[-1]]
    squared = jnp.sum(selected ** 2, axis=(1, 2))
    # Floor before taking the square root so backprop at a zero norm is finite.
    scale = jax.lax.rsqrt(jnp.maximum(squared, gradient_eps ** 2))
    unit = selected * scale[:, None, None]
    cosine = jnp.clip(jnp.sum(unit * target, axis=(1, 2)), -1., 1.)
    return values, cosine, jnp.sqrt(squared), unit


def alignment_loss(cosines, unit, batch, weights, distractor_rho=None):
    """Average valid rows, optionally emphasizing the strongest margin violation."""
    valid = batch["gradient_mask"] == 1
    count = jnp.sum(valid.astype(cosines.dtype))
    denominator = jnp.maximum(count, 1.)
    per_row = 1. - cosines
    if distractor_rho is not None:
        if "gradient_distractors" not in batch or "gradient_distractor_mask" not in batch:
            raise ValueError("Relative supervision requires distractor directions and masks")
        rivals = batch["gradient_distractors"]
        mask = batch["gradient_distractor_mask"]
        if (rivals.ndim != 4 or rivals.shape[:2] != mask.shape or rivals.shape[0] != unit.shape[0]
                or rivals.shape[2:] != unit.shape[1:]):
            raise ValueError("Expected gradient_distractors [N,K,horizon,axes] and gradient_distractor_mask [N,K]")
        active = valid[:, None] & (mask == 1)
        rivals = jnp.where(active[..., None, None], rivals, 0.)
        target = jnp.where(valid[:, None, None], batch["gradient_target"], 0.)
        similarity = jnp.clip(jnp.sum(rivals * target[:, None], axis=(2, 3)), -1., 1.)
        rival_cosines = jnp.clip(jnp.sum(rivals * unit[:, None], axis=(2, 3)), -1., 1.)
        violation = jax.nn.relu(distractor_rho * (1. - similarity) + rival_cosines - cosines[:, None])
        # Both cosines stay in the gradient graph. Empty rows retain the absolute loss.
        hardest = jnp.max(jnp.where(active, violation, 0.), axis=1, initial=0.)
        per_row = per_row * (1. + hardest)
    loss = jnp.sum(valid * weights * per_row) / denominator
    return loss, count, jnp.sum(valid * cosines) / denominator


def joint_loss(params, config, normalization, batch, score_penalty, gradient_weight, gradient_eps,
               distractor_rho=None):
    """Keep preference scores on original pairs and mix only gradient supervision."""
    values, cosines, _, unit = score_alignment(params, config, normalization, batch, gradient_eps)
    weights = batch["pair_weight"]
    preference = _paired_loss(values, weights, score_penalty)
    # pair_batch places all positives first, followed by all negatives.
    alignment, count, mean = alignment_loss(cosines, unit, batch, jnp.concatenate([weights, weights]),
                                           distractor_rho)
    aux = dict(preference_loss=preference, gradient_count=count, gradient_cosine=mean)
    if "layout" in batch:
        layout = batch["layout"]
        _, cosines, _, unit = score_alignment(params, config, normalization, layout, gradient_eps)
        layout_loss, _, layout_mean = alignment_loss(cosines, unit, layout, jnp.ones_like(cosines),
                                                     distractor_rho)
        fraction = batch["layout_fraction"]
        alignment = (1. - fraction) * alignment + fraction * layout_loss
        aux.update(layout_loss=layout_loss, layout_cosine=layout_mean)
    aux["gradient_loss"] = alignment
    return preference + gradient_weight * alignment, aux


def action_gradient(params, config, normalization, context, context_mask, state, actions):
    """Gradient of summed independent scores with respect to raw actions."""
    return jax.grad(lambda candidate: score(params, config, normalization,
                                           context, context_mask, state, candidate).sum())(actions)
