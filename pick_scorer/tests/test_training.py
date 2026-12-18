"""CPU engineering tests using explicit synthetic features, never policy results."""

import contextlib
import dataclasses
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import jax
import jax.numpy as jnp

from eval.test_build_pick_preferences import write_source
from eval.build_pick_preferences import Args as BuildArgs, build_pick_preferences
from eval.pick_preference_dataset import PreferenceDataset
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import load_checkpoint, save_checkpoint
from pick_scorer.common import file_sha256, preference_fingerprint, read_jsonl
from pick_scorer.data import PairIndex
from pick_scorer.engine import evaluate_pairs, make_predict
from pick_scorer.evaluate import evaluate
from pick_scorer.inference import PickScorer
from pick_scorer.holdout import combine
from pick_scorer.model import ScorerConfig, init_params, score, action_gradient
from pick_scorer.reporting import format_comparison, pair_fingerprint
from pick_scorer.train import Args, _validation_warnings, train


def synthetic_cache(directory, output, include_test=False):
    """Numerical fixture with no pretrained encoder; only tests call this."""
    dataset = PreferenceDataset(directory)
    matches = [row for row in read_jsonl(directory / "matches.jsonl") if include_test or row["split"] != "test"]
    rng = np.random.default_rng(12)
    with h5py.File(output, "w") as handle:
        handle.attrs.update(schema="pick_scorer_features_v1", run_status="complete",
                            preferences_fingerprint=preference_fingerprint(directory),
                            encoder_json=json.dumps({"encoder": "synthetic_test_fixture", "frozen": True,
                                                     "discrete_state_input": False}))
        dtype = h5py.string_dtype()
        for key, field in (("match_ids", "match_id"), ("window_ids", "window_id"), ("splits", "split")):
            handle.create_dataset(key, data=np.asarray([row[field] for row in matches], dtype=dtype))
        samples = [dataset.load_match(row["match_id"])["inputs"] for row in matches]
        handle.create_dataset("state", data=np.asarray([row["state"] for row in samples], np.float32))
        handle.create_dataset("actions", data=np.asarray([row["actions"] for row in samples], np.float32))
        handle.create_dataset("context", data=rng.normal(size=(len(matches), 4, 8)).astype(np.float16))
        mask = np.ones((len(matches), 4), bool)
        mask[:, -1] = False
        handle.create_dataset("context_mask", data=mask)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.config = ScorerConfig(8, 4, width=8, heads=2, layers=1)
        self.params = init_params(self.config, jax.random.PRNGKey(4))
        self.normalization = {"state_mean": [0.] * 8, "state_std": [1.] * 8,
                              "action_mean": [0.] * 7, "action_std": [1.] * 7}
        rng = np.random.default_rng(2)
        self.inputs = (jnp.asarray(rng.normal(size=(2, 4, 8)), dtype=jnp.float32),
                       jnp.asarray([[True, True, True, False]] * 2),
                       jnp.asarray(rng.normal(size=(2, 8)), dtype=jnp.float32),
                       jnp.asarray(rng.normal(size=(2, 5, 7)), dtype=jnp.float32))

    def test_action_gradient_is_nonzero_and_matches_finite_difference(self):
        gradient = np.asarray(action_gradient(self.params, self.config, self.normalization, *self.inputs))
        self.assertTrue(np.isfinite(gradient).all())
        index = np.unravel_index(np.abs(gradient).argmax(), gradient.shape)
        self.assertGreater(abs(gradient[index]), 1e-6)
        delta = jnp.zeros_like(self.inputs[-1]).at[index].set(0.001)
        plus = score(self.params, self.config, self.normalization, *self.inputs[:-1], self.inputs[-1] + delta).sum()
        minus = score(self.params, self.config, self.normalization, *self.inputs[:-1], self.inputs[-1] - delta).sum()
        np.testing.assert_allclose(float((plus - minus) / 0.002), gradient[index], rtol=0.02, atol=0.002)

    def test_raw_action_normalization_remains_in_gradient_chain(self):
        original = action_gradient(self.params, self.config, self.normalization, *self.inputs)
        scaled = dict(self.normalization, action_std=[10.] * 7)
        changed = action_gradient(self.params, self.config, scaled, *self.inputs[:-1], self.inputs[-1] * 10)
        np.testing.assert_allclose(np.asarray(changed) * 10, original, rtol=2e-4, atol=2e-5)

    def test_observation_only_ablation_has_exactly_zero_action_gradient(self):
        config = dataclasses.replace(self.config, action_mode="none")
        derivative = action_gradient(self.params, config, self.normalization, *self.inputs)
        np.testing.assert_array_equal(derivative, np.zeros_like(derivative))

    def test_state_ablation_omits_projection_and_keeps_action_gradients(self):
        config = dataclasses.replace(self.config, state_mode="none")
        params = init_params(config, jax.random.PRNGKey(4))
        self.assertNotIn("state", params)
        for name in params:
            for actual, expected in zip(jax.tree_util.tree_leaves(params[name]),
                                        jax.tree_util.tree_leaves(self.params[name])):
                np.testing.assert_array_equal(actual, expected)
        context, mask, state, actions = self.inputs
        missing_state = jnp.full_like(state, jnp.nan)
        original = score(params, config, self.normalization, *self.inputs)
        changed = score(params, config, self.normalization, context, mask, missing_state, actions)
        np.testing.assert_array_equal(original, changed)
        gradient = action_gradient(params, config, self.normalization, context, mask, missing_state, actions)
        self.assertTrue(np.isfinite(gradient).all())
        self.assertGreater(float(jnp.max(jnp.abs(gradient))), 1e-6)
        both_off = dataclasses.replace(config, action_mode="none")
        derivative = action_gradient(params, both_off, self.normalization, *self.inputs)
        np.testing.assert_array_equal(derivative, np.zeros_like(derivative))

    def test_invalid_camera_tokens_cannot_change_scores(self):
        first = score(self.params, self.config, self.normalization, *self.inputs)
        changed = self.inputs[0].at[:, -1, :].set(1000.)
        second = score(self.params, self.config, self.normalization, changed, *self.inputs[1:])
        np.testing.assert_allclose(first, second, atol=1e-6)


class TrainingIntegrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / "source.hdf5"
        self.preferences = self.directory / "preferences"
        self.features = self.directory / "synthetic_features.hdf5"
        write_source(self.source)
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(BuildArgs(self.source, output_dir=self.preferences))
        synthetic_cache(self.preferences, self.features)
        self.args = Args(self.preferences, self.features, self.directory / "run", epochs=1,
                         batch_size=4, steps_per_epoch=2, width=8, heads=2, layers=1, patience=5)

    def run_training(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return train(args)

    def test_held_out_action_masking_on_same_checkpoint_and_same_pairs(self):
        other = self.directory / "other.hdf5"
        write_source(other)
        with h5py.File(other, "r+") as handle:
            for g in handle["data"].values():
                g.attrs.update(task_key="libero_cf_spatial/10-test.bddl", scene_id="held",
                               split_group_id="held/" + str(g.attrs["init_state_id"]))
        second, joint = self.directory / "second", self.directory / "joint"
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(BuildArgs(other, output_dir=second))
        combine([self.preferences, second], joint, ["spatial:10"])
        features = self.directory / "joint.hdf5"
        synthetic_cache(joint, features, include_test=True)
        args = dataclasses.replace(self.args, preferences_dir=joint, features=features, state_mode="none")
        self.run_training(args)
        full, masked = [evaluate(joint, features, args.output_dir / "best.npz", split="test",
                                 batch_size=4, ablate_actions=value)[0] for value in (False, True)]
        self.assertEqual(full["pair_set_sha256"], masked["pair_set_sha256"])
        self.assertEqual(set(full["metrics"]["by_task"]), {"libero_cf_spatial/10-test.bddl"})
        self.assertIn("10-test.bddl", format_comparison(full, masked))

    def test_normalization_uses_unique_train_windows_and_excludes_validation(self):
        with h5py.File(self.features, "r+") as handle:
            splits = handle["splits"].asstr()[:]
            val = np.flatnonzero(splits == "validation")
            handle["state"][val] = np.full((len(val), 8), 9999., np.float32)
            handle["actions"][val] = np.full((len(val), 5, 7), 9999., np.float32)
        cache = FeatureCache(self.features, self.preferences)
        index = PairIndex(self.preferences, "train")
        norm = cache.fit_normalization(index)
        self.assertEqual(norm["unique_windows"], len(list(index.iter_unique_windows())))
        self.assertLess(max(norm["state_mean"]), 1.)
        self.assertLess(max(norm["action_mean"]), 1.)
        with self.assertRaisesRegex(ValueError, "train only"):
            cache.fit_normalization(PairIndex(self.preferences, "validation"))
        with self.assertRaisesRegex(ValueError, "lacks"):
            cache.require_index(PairIndex(self.preferences, "test"))

    def test_motion_sampling_logged_for_train_draws_and_checkpoint(self):
        manifest = self.preferences / "manifest.json"
        config = json.loads(manifest.read_text(encoding="utf-8"))
        config.pop("phase_sampling_weights", None)
        config.update(sampling_policy="task_target_v1", pair_sampling="motion_priority_v1")
        manifest.write_text(json.dumps(config), encoding="utf-8")
        path = self.preferences / "pairs.jsonl"
        pairs = read_jsonl(path)
        path.write_text("".join(json.dumps(dict(p, sampling={"tier": "close" if i % 3 else "standard"}))
                                + "\n" for i, p in enumerate(pairs)), encoding="utf-8")
        synthetic_cache(self.preferences, self.features)
        index = PairIndex(self.preferences, "train")
        self.run_training(self.args)
        output = self.args.output_dir
        run = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["priority_sampling"], index.priority_sampling)
        checkpoint = load_checkpoint(output / "last.npz")[2]
        self.assertEqual(checkpoint["training_config"]["pair_sampling"]["factors"],
                         index.priority_sampling["factors"])
        history = read_jsonl(output / "history.jsonl")[0]
        counts = history["sampled_priority_counts"]
        self.assertEqual(sum(sum(tiers.values()) for tiers in counts.values()), 8)

    def test_train_checkpoint_resume_and_explicit_evaluation(self):
        status = self.run_training(self.args)
        self.assertFalse(status["test_evaluated"])
        params, optimizer, metadata = load_checkpoint(self.args.output_dir / "last.npz")
        self.assertEqual(int(optimizer["step"]), 2)
        self.assertEqual(metadata["epoch"], 1)
        run = json.loads((self.args.output_dir / "run.json").read_text(encoding="utf-8"))
        index = PairIndex(self.preferences, "train")
        self.assertEqual(run["phase_sampling"], index.phase_sampling)
        self.assertTrue(any("only one initial state" in w for w in run["validation_warnings"]))
        history = read_jsonl(self.args.output_dir / "history.jsonl")
        self.assertEqual(sum(history[0]["sampled_phase_counts"].values()), 8)
        initial = init_params(ScorerConfig(**metadata["model_config"]), jax.random.PRNGKey(self.args.seed))
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(
            jax.tree_util.tree_leaves(initial), jax.tree_util.tree_leaves(params))))
        with self.assertRaises(FileExistsError):
            self.run_training(self.args)
        # Simulate an older checkpoint predating the state ablation switch.
        del metadata["model_config"]["state_mode"]
        save_checkpoint(self.args.output_dir / "last.npz", params, optimizer, metadata)
        self.assertEqual(PickScorer(self.args.output_dir / "last.npz").config.state_mode, "full")
        with self.assertRaisesRegex(ValueError, "Resume data"):
            self.run_training(dataclasses.replace(self.args, epochs=2, resume=True, state_mode="none"))
        self.run_training(dataclasses.replace(self.args, epochs=2, resume=True))
        resumed, opt, _ = load_checkpoint(self.args.output_dir / "last.npz")
        self.assertEqual(int(opt["step"]), 4)
        # Replaying the same epochs uninterrupted must reproduce optimizer and sampling.
        other = dataclasses.replace(self.args, output_dir=self.directory / "uninterrupted", epochs=2)
        self.run_training(other)
        uninterrupted, _, _ = load_checkpoint(other.output_dir / "last.npz")
        for a, b in zip(jax.tree_util.tree_leaves(resumed), jax.tree_util.tree_leaves(uninterrupted)):
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)
        result, records = evaluate(self.preferences, self.features, self.args.output_dir / "best.npz", batch_size=4)
        self.assertEqual(result["state_mode"], "full")
        self.assertEqual(result["metrics"]["count"], len(records))
        self.assertEqual(result["metrics"]["split"], "validation")
        self.assertIn("macro_type_target_accuracy", result["metrics"])
        self.assertEqual(result["checkpoint_sha256"], file_sha256(self.args.output_dir / "best.npz"))
        self.assertEqual(result["preferences_fingerprint"], preference_fingerprint(self.preferences))
        self.assertEqual(result["pair_set_sha256"], pair_fingerprint(records))
        scorer = PickScorer(self.args.output_dir / "best.npz")
        cache = FeatureCache(self.features, self.preferences)
        batch = cache.fetch(cache.match_ids[:2])
        gradient = scorer.action_gradient(batch["context"], batch["context_mask"], batch["state"], batch["actions"])
        self.assertEqual(gradient.shape, (2, 5, 7))
        self.assertTrue(np.isfinite(gradient).all())
        with self.assertRaisesRegex(ValueError, "lacks"):
            evaluate(self.preferences, self.features, self.args.output_dir / "best.npz", split="test")

    def test_validation_warnings_include_missing_targets_types_and_early_windows(self):
        training = PairIndex(self.preferences, "train")
        validation = PairIndex(self.preferences, "validation")
        validation.pair_rows = [row for row in validation.pair_rows
                                if row["pair_type"] == "instruction_swap" and row["positive_target_object"] == "milk_1"]
        training.phase_sampling["expected"]["target_selection"] = 0.3
        validation.phase_sampling["expected"].pop("target_selection", None)
        messages = " ".join(_validation_warnings(training, validation))
        for condition in ("one positive target", "cross_trajectory", "ketchup_1", "no target_selection"):
            self.assertIn(condition, messages)

    def test_action_ablation_cannot_silently_use_full_action_predictor(self):
        cache = FeatureCache(self.features, self.preferences)
        norm = cache.fit_normalization(PairIndex(self.preferences, "train"))
        validation = PairIndex(self.preferences, "validation")
        config = ScorerConfig(8, 4, width=8, heads=2, layers=1)
        with self.assertRaisesRegex(ValueError, "custom predict"):
            evaluate_pairs(None, config, norm, validation, cache, ablate_actions=True, predict=make_predict(config, norm))

    def test_state_free_training_and_inference(self):
        args = dataclasses.replace(self.args, state_mode="none")
        self.run_training(args)
        result, _ = evaluate(self.preferences, self.features, args.output_dir / "best.npz", batch_size=4)
        self.assertEqual(result["state_mode"], "none")
        scorer = PickScorer(args.output_dir / "best.npz")
        self.assertEqual(scorer.config.state_mode, "none")
        self.assertNotIn("state", scorer.params)
        cache = FeatureCache(self.features, self.preferences)
        batch = cache.fetch(cache.match_ids[:2])
        expected = scorer(**batch)
        gradient = scorer.action_gradient(**batch)
        batch["state"] += 100
        np.testing.assert_array_equal(scorer(**batch), expected)
        np.testing.assert_array_equal(scorer.action_gradient(**batch), gradient)
        self.assertGreater(float(jnp.max(jnp.abs(gradient))), 1e-6)

    def test_state_free_training_requires_state_free_prefix(self):
        for flags in ({}, {"discrete_state_input": True},
                      {"discrete_state_input": False, "model_config": {"discrete_state_input": True}}):
            with self.subTest(flags=flags):
                with h5py.File(self.features, "r+") as handle:
                    handle.attrs["encoder_json"] = json.dumps(dict(flags, encoder="Pi05Encoder"))
                with self.assertRaisesRegex(ValueError, "discrete_state_input"):
                    self.run_training(dataclasses.replace(self.args, state_mode="none"))
                self.assertFalse(self.args.output_dir.exists())

    def test_resume_rejects_modified_feature_values_with_identical_metadata(self):
        self.run_training(self.args)
        with h5py.File(self.features, "r+") as handle:
            handle["context"][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "Resume data"):
            self.run_training(dataclasses.replace(self.args, epochs=2, resume=True))

    def test_failed_or_wrong_source_cache_is_rejected(self):
        with h5py.File(self.features, "r+") as handle:
            handle.attrs["run_status"] = "failed"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            FeatureCache(self.features, self.preferences)
        with h5py.File(self.features, "r+") as handle:
            handle.attrs["run_status"] = "complete"
            handle.attrs["preferences_fingerprint"] = "wrong"
        with self.assertRaisesRegex(ValueError, "indices"):
            FeatureCache(self.features, self.preferences)


if __name__ == "__main__":
    unittest.main()
