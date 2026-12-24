"""Serve one π0.5-LIBERO policy with training-free CAG or PSG for eval/main_cf.py."""

import argparse
import inspect
import logging
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

PSG_ROOT = Path(__file__).resolve().parents[2] / "psg"
PSG_WEIGHTS = {"psg": (5.0, 1.0), "psg_g": (5.0, 0.0), "psg_d": (0.0, 1.0)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=["cag_tf", *PSG_WEIGHTS])
    parser.add_argument("--checkpoint-dir", default="gs://openpi-assets/checkpoints/pi05_libero")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--guidance-scale", type=float, help="CAG-TF only (default 1.5)")
    parser.add_argument("--psg-a", type=float, help="PSG grounding weight (default 5)")
    parser.add_argument("--psg-b", type=float, help="PSG direct suppression weight (default 1)")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be a uint32")
    if args.method == "cag_tf":
        if args.psg_a is not None or args.psg_b is not None:
            parser.error("CAG does not use PSG weights")
        if args.guidance_scale is None:
            args.guidance_scale = 1.5
    else:
        if args.guidance_scale is not None:
            parser.error("--guidance-scale applies only to cag_tf")
        if args.method != "psg" and (args.psg_a is not None or args.psg_b is not None):
            parser.error("Use --method psg for custom weights. psg_g and psg_d have fixed weights.")
        a, b = PSG_WEIGHTS[args.method]
        args.psg_a = a if args.psg_a is None else args.psg_a
        args.psg_b = b if args.psg_b is None else args.psg_b
    if any(x is not None and not math.isfinite(x) for x in (args.guidance_scale, args.psg_a, args.psg_b)):
        parser.error("Weights must be finite")
    return args


def _psg_revision():
    if (PSG_ROOT / ".git").exists():
        try:
            return subprocess.check_output(["git", "-C", str(PSG_ROOT), "rev-parse", "HEAD"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            logging.warning("Cannot read the PSG checkout revision")
    return "unknown"


class MethodPolicy:
    """Forward explicit paired noise to the guided sampler on every replan."""

    def __init__(self, guided, metadata):
        self.guided = guided
        self.metadata = metadata

    def infer(self, request):
        obs = dict(request)
        noise = obs.pop("noise", None)
        if not isinstance(noise, np.ndarray) or noise.shape != (10, 32) or noise.dtype != np.float32:
            raise ValueError("Expected (10, 32) float32 noise from eval/main_cf.py")
        if not np.isfinite(noise).all():
            raise ValueError("Noise must be finite")
        if not isinstance(obs.get("prompt"), str) or not obs["prompt"].strip():
            raise ValueError("Expected a nonempty LIBERO instruction")
        actions = np.asarray(self.guided.infer(obs, noise=noise)["actions"])
        if actions.shape != (10, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite (10, 7) LIBERO action chunk")
        return {"actions": actions}


def create_policy(args):
    # Match serve_policy.py. Loading these native dependencies after the tokenizer can segfault.
    # isort: off
    import openpi.training.checkpoints  # noqa: F401

    from openpi.policies import policy_config
    from openpi.training import config
    # isort: on

    train = config.get_config("pi05_libero")
    model = train.model
    if (
        not model.pi05
        or model.discrete_state_input
        or model.mask_language_tokens
        or model.mask_vision_tokens
        or (model.action_horizon, model.action_dim) != (10, 32)
    ):
        raise ValueError("Expected the unmasked JAX pi05_libero configuration")
    metadata = {
        "inference_method": args.method,
        "method_protocol": "pi05_cf_v1",
        "guidance_rng": "psg_query_noise_v1",
        "guidance_scope": "full_episode",
        "seed": args.seed,
        "model_type": "pi05",
        "training_config": train.name,
        "checkpoint": args.checkpoint_dir,
        "sampling_num_steps": 10,
        "state_input_mode": "none",
    }
    if args.method == "cag_tf":
        if __package__:
            from .serve_policy_TF import CounterfactualActionGuidedPolicy
        else:
            from serve_policy_TF import CounterfactualActionGuidedPolicy

        metadata.update(policy_mode="cag_tf", cag_guidance_scale=args.guidance_scale, cag_uncond_empty_prompt=False)
    else:
        if not (PSG_ROOT / "psg/policy.py").is_file():
            raise FileNotFoundError(f"Clone https://github.com/QZhang2111/psg into {PSG_ROOT}")
        sys.path.insert(0, str(PSG_ROOT))
        from psg.policy import PsgPolicy
        from psg.sampler import EULER_STEPS

        metadata.update(
            psg_a=args.psg_a,
            psg_b=args.psg_b,
            psg_revision=_psg_revision(),
            input_modality="vision_language",
            mask_vision_tokens=False,
            mask_language_tokens=False,
            sampling_num_steps=EULER_STEPS,
        )

    # Match PSG's CAG adapter. Passing num_steps to module_jit turns the Python
    # default into a traced scalar and changes the bfloat16 integration.
    base = policy_config.create_trained_policy(train, args.checkpoint_dir, require_jax=True)
    if args.method == "cag_tf":
        default_steps = inspect.signature(type(base._model).sample_actions).parameters["num_steps"].default  # noqa: SLF001
        if default_steps != metadata["sampling_num_steps"]:
            raise ValueError("CAG-TF requires the pi05_libero default of 10 sampling steps")
        guided = CounterfactualActionGuidedPolicy(base, guidance_scale=args.guidance_scale, uncond_empty_prompt=False)
    else:
        guided = PsgPolicy(base, train, a=args.psg_a, b=args.psg_b)
    return MethodPolicy(guided, {**base.metadata, **metadata})


def main():
    args = parse_args()
    policy = create_policy(args)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    logging.info("Serving %s:%d with %s", args.host, args.port, policy.metadata)
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
