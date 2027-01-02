"""CPU contracts for the fixed-window adapter. No OpenPI or JAX required."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pick_scorer import fixed_prompt_gradients as fixed
from pick_scorer.checkpoint import load_checkpoint, save_checkpoint


class FixedPromptTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paths = {k: self.root / (k + ".npz") for k in ("aligned", "full")}
        self.encoder_meta = dict(config_name="pi05_libero", pool_grid=1, context_tokens=4,
                                 discrete_state_input=False, model_config=dict(discrete_state_input=False))
        self.meta = dict(encoder=dict(self.encoder_meta, hidden_dim=1),
                         model_config=dict(state_mode="none", action_mode="full", horizon=5,
                                           context_dim=1, context_length=4),
                         training_cache_sha256="cache", preferences_fingerprint="prefs",
                         normalization=dict(action_mean=[0.] * 7, action_std=[1.] * 7, fit_split="train"))
        for name, path in self.paths.items():
            train = dict(gradient_alignment=dict(axes="xy", weight=.1)) if name == "aligned" else {}
            save_checkpoint(path, {}, {}, dict(self.meta, training_config=train))
        self.prompts = ("second", "first", "zero")
        self.window = dict(image=np.zeros((224, 224, 3), np.uint8), wrist_image=np.ones((224, 224, 3), np.uint8),
                           state=np.arange(8), actions=np.arange(35, dtype=np.float32).reshape(5, 7),
                           prompt="ignore", oracle_target="ignore", future_image="ignore")
        self.mask = np.array([True, True, False, True])
        self.inputs = []

    def adapter(self):
        def encode(obs):
            self.inputs.append(obs)
            code = {"first": -1., "second": 3.001, "zero": 0.}[obs["prompt"]]
            return np.array([[1.], [2.], [0.], [code]], np.float32), self.mask

        def head(path):
            scale = 1 if path.stem == "aligned" else 2

            def gradient(context, mask, state, actions):
                np.testing.assert_array_equal(state, np.zeros((1, 8)))
                np.testing.assert_array_equal(actions[0], self.window["actions"])
                np.testing.assert_array_equal(mask[0], self.mask)
                # Derivative of a linear head with different weights for each control.
                return scale * context[0, -1, 0] * np.arange(1, 36).reshape(1, 5, 7)

            scorer = Mock(metadata=load_checkpoint(path)[2], action_gradient=gradient)
            scorer.side_effect = lambda *args: (gradient(*args) * args[-1]).sum((1, 2))
            return scorer

        encoder = SimpleNamespace(metadata=self.encoder_meta.copy(), encode=encode)
        with patch.object(fixed, "Pi05Encoder", return_value=encoder) as create, patch.dict(
                sys.modules, {"pick_scorer.inference": SimpleNamespace(PickScorer=head)}):
            adapter = fixed.FixedPromptGradients(self.root, self.paths)
            create.assert_called_once_with("pi05_libero", self.root, pool_grid=1)
            return adapter

    def test_three_prefix_calls_for_two_heads_and_unchanged_raw_gradients(self):
        result = self.adapter().score(self.window, self.prompts)
        self.assertEqual([obs["prompt"] for obs in self.inputs], list(self.prompts))
        for obs in self.inputs:
            self.assertEqual(set(obs), {"image", "wrist_image", "state", "prompt"})
            for key in ("image", "wrist_image", "state"):
                np.testing.assert_array_equal(obs[key], self.window[key])
        codes = np.array([3.001, -1, 0], np.float16).astype(np.float32)
        for name, scale in (("aligned", 1), ("full", 2)):
            expected = scale * codes[:, None, None] * np.arange(1, 36).reshape(1, 5, 7)
            np.testing.assert_array_equal(result[name]["gradients"], expected[:, :, :2])
            np.testing.assert_allclose(result[name]["scores"], (expected * self.window["actions"]).sum((1, 2)))

    def test_two_target_binding_without_padding_or_changing_three_prompt_contract(self):
        adapter = self.adapter()
        with self.assertRaises(ValueError):
            adapter.score(self.window, self.prompts[:2])
        result = adapter.score_prompts(self.window, self.prompts[:2])
        self.assertEqual(len(self.inputs), 2)
        self.assertEqual(result["aligned"]["gradients"].shape, (2, 5, 2))
        self.assertEqual(result["full"]["scores"].shape, (2,))

    def test_bad_inputs_masks_and_nonfinite_head_outputs_are_rejected(self):
        adapter = self.adapter()
        for bad in (dict(actions=np.zeros((4, 7))), dict(actions=np.full((5, 7), np.nan)),
                    dict(state=np.full(8, np.inf)), dict(image=self.window["image"].astype(float))):
            with self.assertRaises(ValueError):
                adapter.score(dict(self.window, **bad), self.prompts)
        self.assertFalse(self.inputs)
        for i in range(4):
            self.mask[i] = ~self.mask[i]
            with self.assertRaisesRegex(ValueError, "mask"):
                adapter.score(self.window, self.prompts)
            self.mask[i] = ~self.mask[i]
        adapter.scorers["full"].action_gradient = lambda *args: np.full((1, 5, 7), np.nan)
        with self.assertRaises(FloatingPointError):
            adapter.score(self.window, self.prompts)

    def test_checkpoint_roles_backbone_and_training_data_are_checked(self):
        with self.assertRaisesRegex(ValueError, "XY alignment"):
            fixed.validate_checkpoints({"aligned": self.paths["full"]})
        self.encoder_meta["discrete_state_input"] = True
        with self.assertRaisesRegex(ValueError, "backbone"):
            self.adapter()
        changed = dict(self.meta, training_config={}, preferences_fingerprint="different")
        save_checkpoint(self.paths["full"], {}, {}, changed)
        with self.assertRaisesRegex(ValueError, "training data"):
            fixed.validate_checkpoints(self.paths)


if __name__ == "__main__":
    unittest.main()
