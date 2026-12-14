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
    positive, negative = jnp.split(values, 2)
    # Class/type balancing happens in the sampler, not via the raw pair counts.
    # Divide by batch size so a uniform batch of low-confidence grasp windows
    # retains its lower weight instead of canceling it by weight normalization.
    loss = jnp.mean(batch["pair_weight"] * jax.nn.softplus(-(positive - negative)))
    return loss + score_penalty * jnp.mean(values ** 2)


def action_gradient(params, config, normalization, context, context_mask, state, actions):
    """Gradient of summed independent scores with respect to raw actions."""
    return jax.grad(lambda candidate: score(params, config, normalization,
                                           context, context_mask, state, candidate).sum())(actions)
