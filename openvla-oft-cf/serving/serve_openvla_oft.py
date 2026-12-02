# scripts/serve_openvla.py
import logging
import math
from dataclasses import dataclass, replace
from typing import Literal, Optional

import tyro
from prismatic.vla.constants import NUM_ACTIONS_CHUNK
from websocket_policy_server import WebsocketPolicyServer

from openvla_oft_policy import OpenVLAOFTPolicy
from serve_openvla_oft_TF import CounterfactualActionGuidedOpenVLAOFTPolicy as CAGTFPolicy
from serve_openvla_oft_VA import CounterfactualActionGuidedOpenVLAOFTPolicy as CAGVAPolicy


@dataclass
class Args:
    model_path: str
    # Required vision/language ablation. Takes precedence over the legacy flags below.
    modality: Literal["language", "vision", "vision_language"]
    # Ordinary inference, same-model CAG, or CAG with a separate VA checkpoint.
    policy_mode: Literal["normal", "cag_tf", "cag_va"] = "normal"
    # CAG guidance strength; used only with cag_tf or cag_va.
    guidance_scale: float = 2.0
    # Required only for cag_va; model_path is always the conditioned checkpoint.
    unconditioned_model_path: Optional[str] = None
    # Port for the WebSocket inference server.
    port: int = 8010
    # Device used to load policy weights.
    device: str = "cuda"
    # Legacy flag, resolved from --modality before creating the policy.
    empty_language: bool = False
    # Standard LIBERO suite used to choose normalization statistics.
    task_suite_name: str = "libero_spatial"
    # Number of actions in each open-loop chunk.
    num_open_loop_steps: int = NUM_ACTIONS_CHUNK
    # Include robot proprioceptive state.
    use_proprio: bool = True
    # Number of camera images passed to the model.
    num_images_in_input: int = 2
    # Apply the checkpoint's center-crop preprocessing.
    center_crop: bool = True
    # Load model weights with 8-bit quantization.
    load_in_8bit: bool = False
    # Load model weights with 4-bit quantization.
    load_in_4bit: bool = False
    # Use the continuous L1 action head; false selects discrete action tokens.
    use_l1_regression: bool = True
    # Legacy flag, resolved from --modality before creating the policy.
    mask_vision_tokens: bool = False


def _policy_metadata(policy, modality):
    """Describe one policy branch without mutating its shared metadata."""
    empty_language = policy.empty_language
    mask_vision_tokens = policy.cfg.mask_vision_tokens
    use_proprio = policy.cfg.use_proprio
    state_visible = use_proprio and not mask_vision_tokens
    return {
        **getattr(policy, "metadata", {}),
        "model_type": "openvla_oft",
        "model_backend": "pytorch",
        "policy_mode": "normal",
        "input_modality": modality,
        "empty_language": empty_language,
        "mask_vision_tokens": mask_vision_tokens,
        "language_ablation_method": "empty_prompt" if empty_language else "none",
        "vision_ablation_method": "attention_mask" if mask_vision_tokens else "none",
        # The current model masks the entire inserted span, including proprio.
        "vision_mask_scope": "inserted_patch_span" if mask_vision_tokens else "none",
        "use_proprio": use_proprio,
        "state_input_visible": state_visible,
        "state_input_mode": "continuous" if state_visible else "none",
        "checkpoint": policy.cfg.pretrained_checkpoint,
        "num_images_in_input": policy.cfg.num_images_in_input,
        "task_suite_name": policy.cfg.task_suite_name,
    }


def main(args: Args):
    if args.modality not in ("language", "vision", "vision_language"):
        raise ValueError(f"Unsupported input modality: {args.modality!r}")
    if args.policy_mode not in ("normal", "cag_tf", "cag_va"):
        raise ValueError(f"Unsupported policy mode: {args.policy_mode!r}")
    if args.policy_mode != "normal":
        if args.modality != "vision_language":
            raise ValueError("CAG requires --modality vision_language for its conditioned branch.")
        if not math.isfinite(args.guidance_scale) or args.guidance_scale <= 0:
            raise ValueError("CAG guidance_scale must be finite and positive.")
    if args.policy_mode == "cag_va":
        if not args.unconditioned_model_path or not args.unconditioned_model_path.strip():
            raise ValueError("--policy_mode cag_va requires --unconditioned_model_path.")
    elif args.unconditioned_model_path is not None:
        raise ValueError("--unconditioned_model_path is only used with --policy_mode cag_va.")

    args = replace(
        args,
        empty_language=args.modality == "vision",
        mask_vision_tokens=args.modality == "language",
    )
    logging.info(
        "Serving OpenVLA-OFT with policy_mode=%s, modality=%s, empty_language=%s, "
        "mask_vision_tokens=%s, use_proprio=%s",
        args.policy_mode, args.modality, args.empty_language, args.mask_vision_tokens, args.use_proprio,
    )
    options = dict(
        device=args.device,
        empty_language=args.empty_language,
        task_suite_name=args.task_suite_name,
        num_open_loop_steps=args.num_open_loop_steps,
        use_proprio=args.use_proprio,
        num_images_in_input=args.num_images_in_input,
        center_crop=args.center_crop,
        load_in_8bit=args.load_in_8bit,
        load_in_4bit=args.load_in_4bit,
        use_l1_regression=args.use_l1_regression,
        mask_vision_tokens=args.mask_vision_tokens,
    )
    base_policy = OpenVLAOFTPolicy(args.model_path, **options)
    conditioned_metadata = _policy_metadata(base_policy, args.modality)
    if args.policy_mode == "normal":
        policy = base_policy
        metadata = conditioned_metadata
    else:
        if args.policy_mode == "cag_tf":
            policy = CAGTFPolicy(base_policy, guidance_scale=args.guidance_scale)
            # The TF wrapper blanks the prompt for its second pass through this model.
            unconditioned_metadata = {
                **conditioned_metadata,
                "input_modality": "vision",
                "empty_language": True,
                "language_ablation_method": "empty_prompt",
            }
        else:
            unconditioned_policy = OpenVLAOFTPolicy(
                args.unconditioned_model_path, **{**options, "empty_language": True},
            )
            policy = CAGVAPolicy(
                conditioned_policy=base_policy,
                unconditioned_policy=unconditioned_policy,
                guidance_scale=args.guidance_scale,
            )
            unconditioned_metadata = _policy_metadata(unconditioned_policy, "vision")
        metadata = {
            **policy.metadata,
            "model_type": "openvla_oft",
            "model_backend": "pytorch",
            "policy_mode": args.policy_mode,
            # A dual-branch policy has no single verified ablation modality.
            "input_modality": None,
            "checkpoint": args.model_path,
            "task_suite_name": base_policy.cfg.task_suite_name,
            "cag_variant": args.policy_mode[len("cag_"):],
            "cag_guidance_scale": args.guidance_scale,
            "cag_guidance_space": "actions" if args.use_l1_regression else "logits",
            "cag_conditioned_checkpoint": conditioned_metadata["checkpoint"],
            "cag_unconditioned_checkpoint": unconditioned_metadata["checkpoint"],
            "branches": {"conditioned": conditioned_metadata, "unconditioned": unconditioned_metadata},
        }
    logging.info("Policy metadata: %s", metadata)
    server = WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
