"""Guide pi0.5 picks with the action gradient of the requested instruction alone."""

import argparse
import inspect
import json
from pathlib import Path
import types

import numpy as np

from .checkpoint import load_checkpoint
from .common import file_sha256, preference_fingerprint
from .encoder import CAMERA_ORDER, PATCH_GRID, Pi05Encoder, _pool_prefix_impl, prepare_request


def _action_transform(transform, horizon, dim):
    """Recover the actual policy's affine LIBERO output map and verify it.

    The host transform is NumPy-only. Its state-independent, per-coordinate
    slopes are needed to differentiate through action unnormalization in JAX.
    """
    def apply(x, state):
        return np.asarray(transform({"actions": x.copy(), "state": state.copy()})["actions"], np.float32)

    zeros = np.zeros((horizon, dim), np.float32)
    state = np.zeros(dim, np.float32)
    offset = apply(zeros, state)
    scale = apply(zeros + 1, state) - offset
    probe = np.random.default_rng(0).uniform(-1, 1, zeros.shape).astype(np.float32)
    if (offset.shape != (horizon, 7) or not np.isfinite(scale).all() or not np.isfinite(offset).all()
            or np.any(scale[:, :3] <= 0)
            or not np.allclose(apply(probe, state + 1), probe[:, :7] * scale + offset, atol=2e-6, rtol=2e-5)):
        raise ValueError("Expected the state-independent, per-axis pi05_libero output transform")
    return offset, scale


def _flow_direction(x, velocity, time, *, gradient, offset, scale, strength, max_time):
    """Bound the L2 norm of the velocity correction in normalized XYZ coordinates."""
    import jax
    import jax.numpy as jnp

    def guide(_):
        # Rectified flow with t=1 noise. Treat the velocity estimate as constant
        # so the guidance does not backpropagate through the frozen action expert.
        estimate = x[:, :5, :7] - time * jax.lax.stop_gradient(velocity[:, :5, :7])
        raw = estimate * scale[:5] + offset[:5]
        grad = gradient(raw)[:, :, :3] * scale[:5, :3]
        # Do not amplify a nearly zero gradient to full strength.
        norm = jnp.linalg.norm(grad, axis=(1, 2), keepdims=True)
        correction = strength * grad / jnp.maximum(norm, 1.0)
        return jnp.zeros_like(x).at[:, :5, :3].set(correction.astype(x.dtype))

    return jax.lax.cond(time <= max_time + 1e-6, guide, lambda _: jnp.zeros_like(x), operand=None)


class GuidedPickPolicy:
    """Share the policy's single instruction-conditioned prefix with the scorer."""

    def __init__(self, preferences_dir, checkpoint_dir, checkpoint, *, scene_id=None,
                 strength=0.1, max_time=0.5, seed=0):
        if (not np.isfinite([strength, max_time]).all() or strength < 0
                or not 0.1 <= max_time <= 1.0 or seed < 0):
            raise ValueError("Use finite strength >= 0, max_time in [0.1, 1] and seed >= 0")
        checkpoint_hash = file_sha256(checkpoint)
        metadata = load_checkpoint(checkpoint)[2]
        if preferences_dir is not None and preference_fingerprint(preferences_dir) != metadata["preferences_fingerprint"]:
            raise ValueError("Scorer does not belong to these preference indices")
        expected = metadata["encoder"]
        if (expected["config_name"] != "pi05_libero" or metadata["model_config"]["horizon"] != 5
                or metadata["model_config"]["action_mode"] != "full"):
            raise ValueError("Guidance requires pi05_libero and a 5-step action-conditioned scorer")
        self.encoder = Pi05Encoder("pi05_libero", checkpoint_dir, pool_grid=expected["pool_grid"])
        if dict(self.encoder.metadata, hidden_dim=metadata["model_config"]["context_dim"]) != expected:
            raise ValueError("Online backbone, source or preprocessing differs from scorer export")

        # The encoder imports OpenPI checkpoints before the model and JAX.
        import jax
        from openpi.shared import nnx_utils
        from .inference import PickScorer

        self.scorer = PickScorer(checkpoint)
        if file_sha256(checkpoint) != checkpoint_hash:
            raise ValueError("Scorer changed during initialization")
        self.policy = self.encoder.policy
        self.seed_key = jax.random.key(seed)
        self.policy._rng = self.seed_key
        self.strength = strength
        model = self.policy._model
        if strength and "guidance_factory" not in inspect.signature(model.sample_actions).parameters:
            raise ValueError("Load this repository's updated openpi-cf before exporting and training the scorer")
        if model.action_horizon != 10 or model.action_dim < 7:
            raise ValueError("Expected a pi05_libero ten-step policy")
        offset, scale = _action_transform(self.policy._output_transform, model.action_horizon, model.action_dim)
        scorer = self.scorer
        pool_grid = expected["pool_grid"]

        def sample(module, rng, obs, state):
            import jax.numpy as jnp

            def prepare(hidden, mask):
                ctx, valid = _pool_prefix_impl(hidden[0].astype(jnp.float32), mask[0], len(CAMERA_ORDER),
                                               pool_grid, PATCH_GRID, jnp)
                # Match the float16 cache round-trip used by training.
                context = ctx[None].astype(jnp.float16).astype(jnp.float32)

                def gradient(raw):
                    return scorer.action_gradient(context, valid[None], state, raw)

                return lambda x, v, t: _flow_direction(x, v, t, gradient=gradient, offset=offset, scale=scale,
                                                        strength=strength, max_time=max_time)

            return module.sample_actions(rng, obs, guidance_factory=prepare)

        self.sample = nnx_utils.module_jit(types.MethodType(sample, model))
        self.metadata = dict(self.policy.metadata, training_config="pi05_libero", model_type="pi05",
                             input_modality="vision_language", mask_vision_tokens=False, mask_language_tokens=False,
                             state_input_mode="none", sampling_num_steps=10, scene_id=scene_id,
                             guidance_rng="per_query_v1",
                             scorer_state_mode=self.scorer.config.state_mode, scorer_sha256=checkpoint_hash,
                             guidance_strength=strength, guidance_max_time=max_time, seed=seed,
                             guidance="direct_xyz" if strength else "disabled")

    def infer(self, request):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        request = dict(request)
        # A paired experiment may supply a noise key. Ordinary policy clients
        # only need the current observation and instruction.
        if "guidance_query_key" in request:
            key = request.pop("guidance_query_key")
            if type(key) is not int or not 0 <= key < 2**32:
                raise ValueError("Invalid per-query sampling key")
            self.policy._rng = jax.random.fold_in(self.seed_key, np.uint32(key))
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty instruction prompt is required")
        if self.strength == 0:
            return self.policy.infer(request)
        inputs = {name: request["observation/" + name] for name in ("image", "wrist_image", "state")}
        transformed = self.policy._input_transform(prepare_request(dict(inputs, prompt=prompt)))
        obs = Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], transformed))
        self.policy._rng, rng = jax.random.split(self.policy._rng)
        actions = self.sample(rng, obs, np.asarray(inputs["state"], np.float32)[None])
        output = self.policy._output_transform({"actions": np.asarray(actions[0]), "state": transformed["state"]})
        if not np.isfinite(output["actions"]).all():
            raise ValueError("Nonfinite guided actions")
        return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint-dir", "checkpoint"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--preferences-dir", type=Path, help="Optional training index fingerprint check")
    parser.add_argument("--scene-id", help="Optionally restrict paired collection to this scene")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strength", type=float, required=True, help="0 runs the original pi0.5 sampler")
    parser.add_argument("--max-time", type=float, default=0.5)
    args = vars(parser.parse_args(argv))
    host, port = args.pop("host"), args.pop("port")
    policy = GuidedPickPolicy(**args)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    print(json.dumps(policy.metadata, ensure_ascii=False), flush=True)
    WebsocketPolicyServer(policy, host=host, port=port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
