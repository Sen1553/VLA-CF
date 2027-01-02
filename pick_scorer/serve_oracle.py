"""Simulator-only Train6 reference direction, using the regular XY flow hook.

The client computes J.T @ u from a separate unguided five-step rollout with
the same observation and noise key. The direction is fixed for one query and
is not part of the frozen policy observation. No scoring head is loaded.
"""

import argparse
import inspect
import json
from pathlib import Path
import re
import types

import numpy as np

from .encoder import Pi05Encoder, prepare_request
from .serve_guided import GuidedPickPolicy, _action_transform, _flow_direction


PROTOCOL = "train6_shadow_xy_v1"


def _direction(value):
    xy = np.asarray(value)
    if xy.shape != (5, 2) or xy.dtype.kind not in "fiu" or not np.isfinite(xy).all():
        raise ValueError("Expected finite oracle_raw_xy with shape (5, 2)")
    if np.any(xy) and not np.isclose(np.linalg.norm(xy.astype(float)), 1., atol=1e-5, rtol=0):
        raise ValueError("oracle_raw_xy must have unit norm over all five steps or be zero")
    return xy.astype(np.float32)


class OraclePickPolicy(GuidedPickPolicy):
    """Reuse the paired RNG wrapper, replacing the scorer by a dynamic JIT input."""

    def __init__(self, checkpoint_dir, *, strength, seed, jacobian_sha256):
        if (not np.isfinite(strength) or strength <= 0 or type(seed) is not int
                or not 0 <= seed < 2**32 or not re.fullmatch("[0-9a-f]{64}", jacobian_sha256)):
            raise ValueError("Expected positive strength, uint32 seed and a Jacobian SHA-256")
        # Keep the encoder's checkpoint / JAX import order on Linux.
        self.encoder = Pi05Encoder("pi05_libero", checkpoint_dir)
        import jax
        from openpi.shared import nnx_utils

        self.policy = self.encoder.policy
        self.seed_key = jax.random.key(seed)
        self.policy._rng = self.seed_key
        self.strength = strength
        model = self.policy._model
        if (model.action_horizon != 10 or model.action_dim < 7
                or "guidance_factory" not in inspect.signature(model.sample_actions).parameters):
            raise ValueError("Expected this repository's ten-step pi05_libero with flow guidance")
        offset, scale = _action_transform(self.policy._output_transform, model.action_horizon, model.action_dim)

        def sample(module, rng, obs, direction):
            def prepare(hidden, mask):
                # The shared hook applies the raw-to-policy chain rule before
                # unit normalization and activates only at t=.5,.4,.3,.2,.1.
                return lambda x, v, t: _flow_direction(
                    x, v, t, gradient=lambda raw: direction, offset=offset, scale=scale,
                    strength=strength, max_time=.5, axes="xy", normalization="unit")

            return module.sample_actions(rng, obs, guidance_factory=prepare)

        self.sample = nnx_utils.module_jit(types.MethodType(sample, model))
        encoder = self.encoder.metadata
        self.metadata = dict(
            self.policy.metadata, training_config="pi05_libero", model_type="pi05",
            input_modality="vision_language", mask_vision_tokens=False, mask_language_tokens=False,
            state_input_mode="none", sampling_num_steps=10, scene_id=None, guidance_rng="per_query_v1",
            scorer_state_mode="none", scorer_sha256=None, guidance_strength=strength, seed=seed,
            guidance_max_time=.5, guidance_axes="xy", guidance_normalization="unit",
            guidance_stop="client_pick_complete_v1", guidance="oracle_xy", oracle_protocol=PROTOCOL,
            oracle_jacobian_sha256=jacobian_sha256, oracle_pi_sha256=encoder["checkpoint_sha256"],
            oracle_model_source_sha256=encoder["model_source_sha256"])

    def infer(self, request):
        if "guidance_query_key" not in request or "guidance_enabled" not in request:
            raise ValueError("Train6 oracle requires explicit guidance_query_key and guidance_enabled")
        return super().infer(request)

    def _infer(self, request, enabled):
        # GuidedPickPolicy.infer has checked and removed the key and enable flag.
        if set(request) != ({"observation/image", "observation/wrist_image", "observation/state", "prompt"}
                            | ({"oracle_raw_xy"} if enabled else set())):
            raise ValueError("Expected ordinary policy inputs plus oracle_raw_xy only when guidance is enabled")
        if not enabled:
            return self.policy.infer(request)
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        direction = _direction(request["oracle_raw_xy"])
        inputs = {k: request["observation/" + k] for k in ("image", "wrist_image", "state")}
        transformed = self.policy._input_transform(prepare_request(dict(inputs, prompt=request["prompt"])))
        obs = Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None], transformed))
        self.policy._rng, rng = jax.random.split(self.policy._rng)
        actions = self.sample(rng, obs, direction[None])
        out = self.policy._output_transform({"actions": np.asarray(actions[0]), "state": transformed["state"]})
        if np.shape(out["actions"]) != (10, 7) or not np.isfinite(out["actions"]).all():
            raise ValueError("Invalid oracle-guided actions")
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--strength", required=True, type=float)
    parser.add_argument("--jacobian-sha256", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = vars(parser.parse_args(argv))
    host, port = args.pop("host"), args.pop("port")
    policy = OraclePickPolicy(**args)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    print(json.dumps(policy.metadata, ensure_ascii=False), flush=True)
    WebsocketPolicyServer(policy, host=host, port=port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
