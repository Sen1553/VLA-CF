"""OpenVLA action/CAG regressions without importing models or simulator runtimes."""

import ast
import contextlib
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple
import unittest
from unittest.mock import Mock

import numpy as np


SERVING = Path(__file__).resolve().parents[1] / "openvla-oft-cf" / "serving"


def load_class(filename, name, **dependencies):
    path = SERVING / filename
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    namespace = {
        "Any": Any, "Dict": Dict, "Optional": Optional, "Tuple": Tuple,
        "np": np, "logging": logging, "_base_policy": SimpleNamespace(BasePolicy=object),
        "_ServingConfig": SimpleNamespace, "OpenVLAOFTPolicy": object,
        **dependencies,
    }
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace[name], namespace


def observation():
    return {
        "observation/image": np.ones((2, 2, 3)),
        "observation/wrist_image": np.full((2, 2, 3), 2),
        "observation/state": np.zeros(8),
        "prompt": "Pick Up Milk",
    }


def make_policy(*, use_l1=True, empty_language=False):
    calls = []

    # Deliberately match upstream's signature: an accidental return_logits
    # keyword must fail here exactly as it did on the user's server.
    def get_action(cfg, model, obs, task_label, processor=None, action_head=None,
                   proprio_projector=None, noisy_action_projector=None, use_film=False):
        calls.append((model, obs, task_label))
        return np.full((8, 7), 3.0 if task_label else 1.0)

    policy_class, namespace = load_class(
        "openvla_oft_policy.py", "OpenVLAOFTPolicy", get_action=get_action,
        normalize_gripper_action=lambda actions, binarize: actions,
        invert_gripper_action=lambda actions: actions,
    )
    policy = policy_class.__new__(policy_class)
    policy.cfg = SimpleNamespace(
        use_film=False, use_l1_regression=use_l1, num_images_in_input=2,
        unnorm_key="libero_object_no_noops", pretrained_checkpoint="/checkpoint",
    )
    policy.model = SimpleNamespace(predict_action=Mock())
    policy.processor = Mock()
    policy.action_head = object() if use_l1 else None
    policy.proprio_projector = None
    policy.noisy_action_projector = None
    policy.device = "cpu"
    policy.empty_language = empty_language
    policy._metadata = {"policy_name": "OpenVLA", "policy_mode": "normal"}
    return policy, namespace, calls


def make_cag(variant, conditioned, unconditioned=None, scale=2.0):
    wrapper_class, _ = load_class(
        "serve_openvla_oft_{}.py".format(variant.upper()),
        "CounterfactualActionGuidedOpenVLAOFTPolicy",
    )
    if variant == "tf":
        return wrapper_class(conditioned, guidance_scale=scale)
    return wrapper_class(conditioned, unconditioned, guidance_scale=scale)


class OpenVLAInferenceTest(unittest.TestCase):
    def test_normal_inference_uses_upstream_api_for_both_action_formats(self):
        for use_l1 in (True, False):
            for empty_language in (False, True):
                with self.subTest(use_l1=use_l1, empty_language=empty_language):
                    policy, _, calls = make_policy(use_l1=use_l1, empty_language=empty_language)
                    obs = observation()
                    result = policy.infer(obs)
                    self.assertEqual(set(result), {"actions"})
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0][2], "" if empty_language else obs["prompt"])
                    np.testing.assert_array_equal(result["actions"], 1.0 if empty_language else 3.0)
                    policy.model.predict_action.assert_not_called()
                    self.assertEqual(obs["prompt"], "Pick Up Milk")

    def test_l1_optional_logits_returns_none_without_requiring_logits_api(self):
        policy, _, calls = make_policy()
        result = policy.infer_with_logits(observation())
        self.assertEqual(len(calls), 1)
        self.assertIsNone(result["action_logits"])
        policy.model.predict_action.assert_not_called()

    def test_discrete_logits_preserve_image_preprocessing_prompt_and_model_tuple(self):
        for image_count in (1, 2):
            with self.subTest(image_count=image_count):
                policy, namespace, calls = make_policy(use_l1=False)
                policy.cfg.num_images_in_input = image_count
                image_preparer = Mock(side_effect=lambda images, cfg: images)
                transfers = []

                class Batch(dict):
                    def to(self, device, dtype):
                        transfers.append((device, dtype))
                        return self

                processor = Mock(side_effect=lambda prompt, image: Batch(
                    pixel_values=np.full((1, 1, 2, 2), image[0, 0, 0]),
                    input_ids=np.array([[1, 2]]),
                ))
                namespace.update({
                    "prepare_images_for_vla": image_preparer,
                    "torch": SimpleNamespace(
                        inference_mode=contextlib.nullcontext, bfloat16="bfloat16",
                        cat=lambda values, dim: np.concatenate(values, axis=dim),
                    ),
                })
                policy.processor = processor
                actions = np.full((8, 7), 0.25)
                logits = np.arange(24).reshape(1, 8, 3)
                policy.model.predict_action.return_value = (actions, object(), logits)
                obs = observation()
                result = policy.infer_with_logits(obs)
                self.assertEqual(calls, [])
                self.assertEqual(len(image_preparer.call_args.args[0]), image_count)
                self.assertEqual(processor.call_count, image_count)
                for call in processor.call_args_list:
                    self.assertEqual(call.args[0], "In: What action should the robot take to pick up milk?\nOut:")
                self.assertEqual(transfers, [("cpu", "bfloat16")] * image_count)
                kwargs = policy.model.predict_action.call_args.kwargs
                self.assertIs(kwargs["return_logits"], True)
                self.assertIs(kwargs["do_sample"], False)
                self.assertEqual(kwargs["unnorm_key"], "libero_object_no_noops")
                self.assertEqual(kwargs["pixel_values"].shape, (1, image_count, 2, 2))
                if image_count == 2:
                    np.testing.assert_array_equal(kwargs["pixel_values"][0, 1], 2)
                np.testing.assert_array_equal(result["actions"], actions)
                self.assertIs(result["action_logits"], logits)
                policy.empty_language = True
                policy.model.predict_action.return_value = (actions, object(), None)
                with self.assertRaisesRegex(ValueError, "requires action logits"):
                    policy.infer_with_logits(obs)
                self.assertEqual(processor.call_args.args[0], "In: What action should the robot take to ?\nOut:")

    def test_continuous_cag_uses_two_action_calls_and_preserves_metadata(self):
        for variant in ("tf", "va"):
            with self.subTest(variant=variant):
                conditioned, _, cond_calls = make_policy()
                unconditioned, _, uncond_calls = make_policy(empty_language=True)
                conditioned.infer_with_logits = Mock(side_effect=AssertionError("Unexpected logits request"))
                unconditioned.infer_with_logits = Mock(side_effect=AssertionError("Unexpected logits request"))
                wrapper = make_cag(variant, conditioned, unconditioned)
                obs = observation()
                result = wrapper.infer(obs)
                calls = cond_calls if variant == "tf" else cond_calls + uncond_calls
                self.assertEqual([call[2] for call in calls], ["Pick Up Milk", ""])
                for _, received, _ in calls:
                    self.assertIs(received["full_image"], obs["observation/image"])
                    self.assertIs(received["state"], obs["observation/state"])
                np.testing.assert_array_equal(result["actions"], np.full((8, 7), 5.0))
                self.assertIsNone(result["action_logits"])
                self.assertEqual(wrapper.metadata["policy_mode"], "cag_" + variant)
                self.assertEqual(wrapper.metadata["cag_guidance_space"], "actions")
                self.assertEqual(wrapper.metadata["cag_guidance_scale"], 2.0)
                self.assertEqual(conditioned.metadata["policy_mode"], "normal")
                self.assertEqual(obs["prompt"], "Pick Up Milk")

    def test_discrete_cag_fuses_logits_then_decodes_for_both_variants(self):
        for variant in ("tf", "va"):
            with self.subTest(variant=variant):
                conditioned, _, _ = make_policy(use_l1=False)
                unconditioned, _, _ = make_policy(use_l1=False, empty_language=True)
                conditioned.infer = Mock(side_effect=AssertionError("Unexpected action-only request"))
                unconditioned.infer = Mock(side_effect=AssertionError("Unexpected action-only request"))
                conditioned.infer_with_logits = Mock(side_effect=lambda obs: {
                    "actions": np.zeros((8, 7)),
                    "action_logits": np.array([3.0, 1.0]) if obs["prompt"] else np.array([1.0, 2.0]),
                })
                unconditioned.infer_with_logits = Mock(return_value={
                    "actions": np.zeros((8, 7)), "action_logits": np.array([1.0, 2.0]),
                })
                conditioned.decode_logits_to_actions = Mock(return_value=np.full((8, 7), 0.5))
                wrapper = make_cag(variant, conditioned, unconditioned)
                result = wrapper.infer(observation())
                expected_logits = np.array([5.0, 0.0])
                np.testing.assert_array_equal(result["action_logits"], expected_logits)
                np.testing.assert_array_equal(conditioned.decode_logits_to_actions.call_args.args[0], expected_logits)
                np.testing.assert_array_equal(result["actions"], np.full((8, 7), 0.5))
                self.assertEqual(wrapper.metadata["cag_guidance_space"], "logits")
                self.assertEqual(conditioned.infer_with_logits.call_count, 2 if variant == "tf" else 1)
                self.assertEqual(unconditioned.infer_with_logits.call_count, 0 if variant == "tf" else 1)

    def test_discrete_cag_rejects_missing_logits(self):
        for variant in ("tf", "va"):
            with self.subTest(variant=variant):
                conditioned, _, _ = make_policy(use_l1=False)
                unconditioned, _, _ = make_policy(use_l1=False)
                for policy in (conditioned, unconditioned):
                    policy.infer_with_logits = Mock(return_value={"actions": np.zeros((8, 7)), "action_logits": None})
                with self.assertRaisesRegex(ValueError, "requires action_logits"):
                    make_cag(variant, conditioned, unconditioned).infer(observation())


if __name__ == "__main__":
    unittest.main()
