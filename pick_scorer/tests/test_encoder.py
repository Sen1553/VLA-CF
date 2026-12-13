"""No-weight contracts for prefix extraction, pooling and real HDF5 export.

Mocks below are explicit test doubles. Production has no fake encoder fallback.
"""

import contextlib
import dataclasses
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np

from pick_scorer import encoder
from pick_scorer import export_features as exporter


def example_inputs(prompt="pick up the milk"):
    return {"image": np.arange(36, dtype=np.uint8).reshape(3, 4, 3),
            "wrist_image": np.arange(36, 72, dtype=np.uint8).reshape(3, 4, 3),
            "state": np.arange(8, dtype=np.float64) / 10,
            "prompt": prompt, "actions": np.ones((5, 7)),
            "oracle_target": "should_not_be_encoded", "future_image": np.full((3, 4, 3), 255)}


class EncoderInputAndPoolingTest(unittest.TestCase):
    def test_request_whitelists_current_inputs_and_keeps_camera_orientation(self):
        inputs = example_inputs()
        request = encoder.prepare_request(inputs)
        self.assertEqual(set(request), {"observation/image", "observation/wrist_image", "observation/state", "prompt"})
        np.testing.assert_array_equal(request["observation/image"], inputs["image"])
        np.testing.assert_array_equal(request["observation/wrist_image"], inputs["wrist_image"])
        request["observation/image"][:] = 0
        request["observation/state"][:] = -10
        self.assertNotEqual(inputs["image"][0, 0, 1], 0)
        self.assertGreaterEqual(inputs["state"][0], 0)

    def test_invalid_image_state_or_prompt_is_rejected(self):
        for key, value in (("image", np.zeros((3, 4, 3), dtype=float)),
                           ("wrist_image", np.zeros((3, 4), dtype=np.uint8)),
                           ("state", np.zeros(7)), ("state", np.full(8, np.nan)),
                           ("prompt", "  "), ("prompt", None)):
            with self.subTest(key=key, value_shape=np.shape(value)), self.assertRaises(ValueError):
                encoder.prepare_request({**example_inputs(), key: value})

    def test_spatial_pooling_preserves_camera_grid_and_ignores_masked_tokens(self):
        patches = np.arange(256, dtype=np.float32)
        hidden = np.concatenate([patches, patches + 1000, patches + 2000, [10, 30, 9999]])[:, None]
        mask = np.ones(771, dtype=bool)
        mask[512:768] = False
        mask[-1] = False
        hidden[512:768] = np.nan  # A missing camera cannot contaminate valid context.
        context, pooled_mask = encoder.pool_prefix_tokens(hidden, mask)
        self.assertEqual(context.shape, (193, 1))
        self.assertEqual(context.dtype, np.float32)
        self.assertEqual(pooled_mask.dtype, np.bool_)
        np.testing.assert_allclose(context[:2, 0], [8.5, 10.5])
        np.testing.assert_allclose(context[64:66, 0], [1008.5, 1010.5])
        self.assertEqual(context[-1, 0], 20.0)
        self.assertTrue(pooled_mask[:128].all())
        self.assertFalse(pooled_mask[128:192].any())
        self.assertTrue(pooled_mask[-1])
        np.testing.assert_array_equal(context[128:192], 0)

    def test_no_valid_language_returns_zero_and_false_language_mask(self):
        hidden = np.ones((257, 2), dtype=np.float32)
        mask = np.ones(257, dtype=bool)
        mask[-1] = False
        context, pooled_mask = encoder.pool_prefix_tokens(hidden, mask, camera_count=1)
        np.testing.assert_array_equal(context[-1], [0, 0])
        self.assertFalse(pooled_mask[-1])

    def test_invalid_pool_shape_mask_or_grid_is_rejected(self):
        hidden, mask = np.ones((771, 2)), np.ones(771, dtype=bool)
        for grid in (0, 3, 32, True, 8.0):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                encoder.pool_prefix_tokens(hidden, mask, pool_grid=grid)
        with self.assertRaises(ValueError):
            encoder.pool_prefix_tokens(hidden, mask.astype(int))
        with self.assertRaises(ValueError):
            encoder.pool_prefix_tokens(hidden[:768], mask[:768])
        hidden[0, 0] = np.nan
        with self.assertRaises(ValueError):
            encoder.pool_prefix_tokens(hidden, mask)


@dataclasses.dataclass
class TestModelConfig:
    pi05: bool = True
    discrete_state_input: bool = False
    mask_language_tokens: bool = False
    mask_vision_tokens: bool = False
    empty_language_probability: float = 0.0


def write_checkpoint(root):
    """Small byte files, not a real or loadable model; only for digest tests."""
    (root / "params/nested").mkdir(parents=True)
    (root / "assets/libero").mkdir(parents=True)
    (root / "params/nested/weights.bin").write_bytes(b"test weights 123")
    (root / "params/metadata.json").write_text('{"shape": [2, 3]}', encoding="utf-8")
    (root / "assets/libero/norm_stats.json").write_text('{"mean": [0, 1]}', encoding="utf-8")
    for name in ("pi0", "gemma", "siglip"):
        (root / (name + ".py")).write_text("# explicit {} source test double\n".format(name), encoding="utf-8")


def fake_dependencies(checkpoint=None):
    """Tiny instrumented stand-ins exercise routing, not actual model accuracy."""
    def tree_map(fn, value):
        if isinstance(value, dict):
            return {key: tree_map(fn, item) for key, item in value.items()}
        return fn(value)

    jax = SimpleNamespace(tree=SimpleNamespace(map=tree_map), lax=SimpleNamespace(stop_gradient=lambda value: value))
    model_module = SimpleNamespace(
        preprocess_observation=lambda rng, observation, train: observation,
        Observation=SimpleNamespace(from_dict=lambda value: SimpleNamespace(**value)),
    )
    model = SimpleNamespace(pi05=True, mask_language_tokens=False, mask_vision_tokens=False,
                            eval=Mock(), sample_actions=Mock(side_effect=AssertionError("No action sampling")))

    def embed_prefix(observation):
        prompt_code = observation.tokenized_prompt[0, 0]
        tokens = np.full((1, 772, 2), prompt_code, dtype=np.float32)
        mask = np.ones((1, 772), dtype=bool)
        mask[:, 512:768] = False
        mask[:, 770:] = False
        return tokens, mask, np.zeros(772, dtype=bool)

    model.embed_prefix = Mock(side_effect=embed_prefix)
    llm = Mock(side_effect=lambda embedded, **kwargs: ([embedded[0] + 100, None], "unused_cache"))
    model.PaliGemma = SimpleNamespace(llm=llm)

    def transform(request):
        code = 1 if "milk" in request["prompt"] else 2
        return {"images": dict(zip(encoder.CAMERA_ORDER, [request["observation/image"],
                          request["observation/wrist_image"], np.zeros_like(request["observation/image"])])),
                "tokenized_prompt": np.asarray([code, 7, 0, 0]), "state": request["observation/state"]}

    policy = SimpleNamespace(_model=model, _input_transform=Mock(side_effect=transform),
                             metadata={"model_backend": "jax"}, infer=Mock(side_effect=AssertionError("No infer")))
    policy_config = SimpleNamespace(create_trained_policy=Mock(return_value=policy))
    config = SimpleNamespace(model=TestModelConfig())
    config_module = SimpleNamespace(get_config=Mock(return_value=config))
    pi0_module = SimpleNamespace(make_attn_mask=lambda mask, ar: mask[:, :, None] & mask[:, None, :],
                                __name__="openpi.models.pi0",
                                __file__=str(checkpoint / "pi0.py") if checkpoint else "unused.py")
    gemma_module = SimpleNamespace(__name__="openpi.models.gemma",
                                  __file__=str(checkpoint / "gemma.py") if checkpoint else "unused.py")
    siglip_module = SimpleNamespace(__name__="openpi.models.siglip",
                                   __file__=str(checkpoint / "siglip.py") if checkpoint else "unused.py")
    deps = (jax, np, model_module, pi0_module, policy_config,
            SimpleNamespace(module_jit=lambda method: method), config_module,
            SimpleNamespace(maybe_download=Mock(return_value=checkpoint)), gemma_module, siglip_module)
    return deps, policy, config


class EncoderRoutingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.checkpoint = Path(temporary.name) / "checkpoint"
        write_checkpoint(self.checkpoint)

    def test_final_prefix_is_encoded_again_when_same_observation_changes_instruction(self):
        deps, policy, _ = fake_dependencies(self.checkpoint)
        with patch.object(encoder, "_dependencies", return_value=deps):
            backbone = encoder.Pi05Encoder("pi05_libero", "explicit-test-checkpoint")
        first, mask = backbone.encode(example_inputs("pick up the milk"))
        second, _ = backbone.encode(example_inputs("pick up the ketchup"))
        self.assertEqual(first.shape, (193, 2))
        self.assertEqual(policy._input_transform.call_count, 2)
        self.assertEqual(policy._model.PaliGemma.llm.call_count, 2)
        self.assertTrue(np.all(first[mask] == 101))  # Final llm output, not raw prefix embedding (1).
        self.assertTrue(np.all(second[mask] == 102))
        policy.infer.assert_not_called()
        policy._model.sample_actions.assert_not_called()
        deps[4].create_trained_policy.assert_called_once_with(deps[6].get_config.return_value,
                                                             str(self.checkpoint.resolve()), require_jax=True)
        deps[7].maybe_download.assert_called_once_with("explicit-test-checkpoint")
        for call in policy._input_transform.call_args_list:
            self.assertNotIn("actions", call.args[0])
            self.assertNotIn("oracle_target", call.args[0])
        for call in policy._model.PaliGemma.llm.call_args_list:
            self.assertIsNone(call.args[0][1])
        self.assertFalse(mask[128:192].any())
        self.assertEqual(backbone.metadata["hidden_dim"], 2)
        self.assertEqual(backbone.metadata["checkpoint_sha256"], encoder.fingerprint_checkpoint(self.checkpoint))
        self.assertEqual(backbone.metadata["openpi_model_source"], "openpi.models.pi0")
        self.assertEqual(set(backbone.metadata["model_source_sha256"]),
                         {"openpi.models.pi0", "openpi.models.gemma", "openpi.models.siglip"})
        self.assertEqual(backbone.metadata["model_config"]["pi05"], True)
        self.assertNotIn("checkpoint_dir", backbone.metadata)
        metadata = backbone.metadata
        metadata["frozen"] = False
        self.assertTrue(backbone.metadata["frozen"])

    def test_checkpoint_replacement_during_loading_is_rejected(self):
        deps, policy, _ = fake_dependencies(self.checkpoint)

        def change_during_load(*args, **kwargs):
            (self.checkpoint / "assets/libero/norm_stats.json").write_bytes(b"changed normalization")
            return policy

        deps[4].create_trained_policy.side_effect = change_during_load
        with patch.object(encoder, "_dependencies", return_value=deps):
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                encoder.Pi05Encoder("pi05_libero", "explicit-test-checkpoint")
        policy._model.embed_prefix.assert_not_called()

    def test_non_pi05_or_masked_config_is_rejected_before_loading(self):
        for name, value in (("pi05", False), ("mask_language_tokens", True),
                            ("mask_vision_tokens", True), ("empty_language_probability", 0.1)):
            deps, policy, config = fake_dependencies()
            setattr(config.model, name, value)
            with self.subTest(name=name), patch.object(encoder, "_dependencies", return_value=deps):
                with self.assertRaises(ValueError):
                    encoder.Pi05Encoder("pi05_libero", "unused")
            deps[4].create_trained_policy.assert_not_called()

    def test_missing_environment_is_explicit_without_fallback(self):
        import builtins
        original_import = builtins.__import__

        def unavailable(name, *args, **kwargs):
            if name == "jax":
                raise ModuleNotFoundError("JAX deliberately unavailable in this test")
            return original_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=unavailable):
            with self.assertRaisesRegex(RuntimeError, "real openpi-cf JAX environment"):
                encoder.Pi05Encoder("pi05_libero", "unused")


class CheckpointFingerprintTest(unittest.TestCase):
    """Filesystem identity checks use only tiny files and standard-library I/O."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.root = self.directory / "checkpoint"
        write_checkpoint(self.root)

    def test_identity_is_stable_across_root_names_order_and_timestamps(self):
        baseline = encoder.fingerprint_checkpoint(self.root)
        other = self.directory / "another-machine-checkpoint-name"
        # Recreate files in reverse order to exercise sorted path enumeration.
        for source in sorted(self.root.rglob("*"), reverse=True):
            if source.is_file():
                target = other / source.relative_to(self.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
                stat = target.stat()
                os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000000))
        self.assertEqual(baseline, encoder.fingerprint_checkpoint(other))
        self.assertEqual(len(baseline), 64)

    def test_weights_and_normalization_both_change_identity(self):
        baseline = encoder.fingerprint_checkpoint(self.root)
        for relative in ("params/nested/weights.bin", "assets/libero/norm_stats.json"):
            with self.subTest(path=relative):
                path = self.root / relative
                original = path.read_bytes()
                path.write_bytes(b"X" + original[1:])  # Same size, different content.
                self.assertNotEqual(encoder.fingerprint_checkpoint(self.root), baseline)
                path.write_bytes(original)
                self.assertEqual(encoder.fingerprint_checkpoint(self.root), baseline)

    def test_relative_names_are_hashed_but_unrelated_root_files_are_not(self):
        baseline = encoder.fingerprint_checkpoint(self.root)
        (self.root / "README.md").write_text("not weights or normalization", encoding="utf-8")
        self.assertEqual(encoder.fingerprint_checkpoint(self.root), baseline)
        (self.root / "params/nested/weights.bin").rename(self.root / "params/nested/renamed.bin")
        self.assertNotEqual(encoder.fingerprint_checkpoint(self.root), baseline)

    def test_hashing_is_read_only_and_rejects_missing_required_assets(self):
        before = {str(path.relative_to(self.root)): (path.read_bytes(), path.stat().st_mtime_ns)
                  for path in self.root.rglob("*") if path.is_file()}
        encoder.fingerprint_checkpoint(self.root)
        after = {str(path.relative_to(self.root)): (path.read_bytes(), path.stat().st_mtime_ns)
                 for path in self.root.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        (self.root / "assets/libero/norm_stats.json").unlink()
        with self.assertRaisesRegex(ValueError, "contains no files"):
            encoder.fingerprint_checkpoint(self.root)

    def test_change_during_streaming_is_detected(self):
        original = encoder._update_file_hash
        calls = []

        def changing_hash(digest, path):
            original(digest, path)
            if not calls:
                (self.root / "params/nested/weights.bin").write_bytes(b"replacement while scanning")
            calls.append(str(path))

        with patch.object(encoder, "_update_file_hash", side_effect=changing_hash):
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                encoder.fingerprint_checkpoint(self.root)

    def test_model_source_hashes_are_named_and_portable(self):
        copied = self.directory / "relocated"
        shutil.copytree(self.root, copied)

        def modules(root):
            return [SimpleNamespace(__name__="openpi.models." + name, __file__=str(root / (name + ".py")))
                    for name in ("pi0", "gemma", "siglip")]

        original = encoder._source_fingerprints(modules(self.root))
        self.assertEqual(original, encoder._source_fingerprints(modules(copied)))
        (copied / "gemma.py").write_text("# changed source\n", encoding="utf-8")
        changed = encoder._source_fingerprints(modules(copied))
        self.assertNotEqual(original["openpi.models.gemma"], changed["openpi.models.gemma"])
        self.assertEqual(original["openpi.models.pi0"], changed["openpi.models.pi0"])


class FeatureExportContractTest(unittest.TestCase):
    def setUp(self):
        from eval import build_pick_preferences as builder
        from eval.test_build_pick_preferences import write_source

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        source = self.directory / "picks.hdf5"
        write_source(source)
        self.preferences = self.directory / "preferences"
        with contextlib.redirect_stdout(io.StringIO()):
            builder.build_pick_preferences(builder.Args(hdf5_path=source, output_dir=self.preferences))
        self.output = self.directory / "features.hdf5"
        self.args = exporter.Args(self.preferences, "explicit-test-checkpoint", self.output)
        self.calls = []
        calls = self.calls

        class ExplicitTestEncoder:
            metadata = {"encoder": "EXPLICIT_UNIT_TEST_DOUBLE", "context_tokens": 3, "hidden_dim": 2}

            def __init__(self, *args, **kwargs):
                pass

            def encode(self, inputs):
                calls.append(inputs)
                code = 1 if "milk" in inputs["prompt"] else 2
                return np.asarray([[code, code], [3, 3], [0, 0]], dtype=np.float32), np.asarray([True, True, False])

        self.encoder_patch = patch.object(exporter, "Pi05Encoder", ExplicitTestEncoder)
        self.encoder_patch.start()
        self.addCleanup(self.encoder_patch.stop)

    def run_export(self, args=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return exporter.export_features(args or self.args)

    def test_default_export_contract_is_sorted_prompt_conditioned_and_excludes_test(self):
        from pick_scorer.common import preference_fingerprint
        from eval.pick_preference_dataset import PreferenceDataset

        report = self.run_export()
        dataset = PreferenceDataset(self.preferences)
        with h5py.File(self.output, "r") as handle:
            self.assertEqual(handle.attrs["schema"], "pick_scorer_features_v1")
            self.assertEqual(handle.attrs["run_status"], "complete")
            self.assertEqual(handle.attrs["preferences_fingerprint"], preference_fingerprint(self.preferences))
            self.assertTrue(handle.attrs["source_hash_verified"])
            identifiers = handle["match_ids"].asstr()[:].tolist()
            self.assertEqual(identifiers, sorted(identifiers))
            self.assertEqual(set(handle["splits"].asstr()[:]), {"train", "validation"})
            self.assertEqual(len(identifiers), report["matches"])
            self.assertEqual(len(self.calls), len(identifiers))
            self.assertEqual(handle["context"].dtype, np.float16)
            self.assertEqual(handle["context_mask"].dtype, np.bool_)
            self.assertEqual(handle["state"].dtype, np.float32)
            self.assertEqual(handle["actions"].shape, (len(identifiers), 5, 7))
            by_window = {}
            for index, identifier in enumerate(identifiers):
                match = dataset.load_match(identifier)
                np.testing.assert_array_equal(handle["state"][index], match["inputs"]["state"].astype(np.float32))
                np.testing.assert_array_equal(handle["actions"][index], match["inputs"]["actions"].astype(np.float32))
                by_window.setdefault(handle["window_ids"].asstr()[index], []).append(handle["context"][index, 0, 0])
            self.assertTrue(all(set(values) == {1.0, 2.0} for values in by_window.values()))
        for inputs in self.calls:
            self.assertEqual(set(inputs), {"image", "wrist_image", "state", "prompt"})

    def test_test_split_can_be_exported_explicitly_and_output_cannot_be_overwritten(self):
        args = exporter.Args(self.preferences, "explicit-test-checkpoint", self.output, splits=("test",))
        self.run_export(args)
        with h5py.File(self.output, "r") as handle:
            self.assertEqual(set(handle["splits"].asstr()[:]), {"test"})
        before = self.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_export(args)
        self.assertEqual(self.output.read_bytes(), before)

    def test_encoder_failure_never_marks_partial_cache_complete(self):
        with patch.object(exporter.Pi05Encoder, "encode", side_effect=RuntimeError("test encoder failed")):
            with self.assertRaisesRegex(RuntimeError, "test encoder failed"):
                self.run_export()
        with h5py.File(self.output, "r") as handle:
            self.assertEqual(handle.attrs["run_status"], "failed")


if __name__ == "__main__":
    unittest.main()
