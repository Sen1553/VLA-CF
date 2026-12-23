"""Synthetic calibration -> labels -> joint training -> raw-gradient evaluation."""

import contextlib
import dataclasses
import io
import unittest

import jax
import numpy as np

from eval import test_estimate_pick_jacobian as calibration
from pick_scorer.build_gradient_labels import main as build_labels
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import load_checkpoint
from pick_scorer.common import read_jsonl
from pick_scorer.evaluate import evaluate
from pick_scorer.inference import PickScorer
from pick_scorer.tests.test_training import synthetic_cache
from pick_scorer.train import Args, train


class JointTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = calibration.JacobianReplayTest()
        cls.addClassCleanup(fixture.doCleanups)
        fixture.setUp()
        cls.root = fixture.root
        features, labels = cls.root / "features.hdf5", cls.root / "labels.npz"
        with contextlib.redirect_stdout(io.StringIO()):
            fixture.plan()
            fixture.cli("replay", "--split", "train")
            fixture.check_fit()
            synthetic_cache(fixture.pref, features)
            build_labels(["--work-dir", str(fixture.work), "--preferences-dir", str(fixture.pref),
                          "--output", str(labels), "--phase", "all", "--splits", "train", "validation"])
        cls.args = Args(fixture.pref, features, cls.root / "aligned", epochs=1, batch_size=4,
                        steps_per_epoch=2, width=8, heads=2, layers=1, state_mode="none",
                        gradient_labels=labels, gradient_weight=0.1, gradient_eps=1e-6)

    def run_training(self, **updates):
        with contextlib.redirect_stdout(io.StringIO()):
            return train(dataclasses.replace(self.args, **updates))

    def test_joint_and_legacy_checkpoints_on_same_validation_matches(self):
        args = self.args
        baseline = self.root / "baseline"
        self.run_training(output_dir=baseline, gradient_weight=0., gradient_labels=None)
        self.assertFalse(self.run_training()["test_evaluated"])
        history = read_jsonl(args.output_dir / "history.jsonl")[0]
        self.assertGreater(history["train_gradient_loss"], 0.)
        self.assertAlmostEqual(history["train_loss"], history["train_preference_loss"] +
                               args.gradient_weight * history["train_gradient_loss"], places=5)
        _, old_opt, old = load_checkpoint(baseline / "best.npz")
        _, new_opt, new = load_checkpoint(args.output_dir / "best.npz")
        self.assertNotIn("gradient_alignment", old["training_config"])
        self.assertEqual(new["training_config"]["gradient_alignment"]["weight"], args.gradient_weight)
        self.assertEqual(old["normalization"], new["normalization"])
        self.assertTrue(any(not np.allclose(a, b) for a, b in zip(
            jax.tree_util.tree_leaves(old_opt["m"]), jax.tree_util.tree_leaves(new_opt["m"]))))

        # Independently compute cosine on unique valid matches, including the
        # negative prompts. Repeated pair positions must not multiply a label.
        with np.load(args.gradient_labels, allow_pickle=False) as labels:
            self.assertNotIn("test", labels["splits"])
            valid = labels["valid"] & (labels["splits"] == "validation")
            identifiers = labels["match_ids"][valid].tolist()
            directions = labels["directions"][valid]
        batch = FeatureCache(args.features, args.preferences_dir).fetch(identifiers)
        for output in (baseline, args.output_dir):
            checkpoint = output / "best.npz"
            # Leave a partial final batch to exercise padding and deduplication.
            result, _ = evaluate(args.preferences_dir, args.features, checkpoint,
                                 batch_size=5, gradient_labels=args.gradient_labels)
            metrics = result["metrics"]["gradient_alignment"]["overall"]
            self.assertEqual(metrics["count"], len(identifiers))
            scorer = PickScorer(checkpoint)
            self.assertNotIn("state", scorer.params)
            gradients = np.asarray(scorer.action_gradient(**batch))[..., :2]
            norms = np.linalg.norm(gradients, axis=(1, 2))
            cosine = (gradients * directions).sum(axis=(1, 2)) / np.maximum(norms, args.gradient_eps)
            self.assertAlmostEqual(metrics["mean_cosine"], float(cosine.mean()), places=5)
            if output == args.output_dir:
                logged = history["validation"]["gradient_alignment"]["overall"]
                self.assertAlmostEqual(logged["mean_cosine"], metrics["mean_cosine"], places=5)

        with self.assertRaises(ValueError):
            self.run_training(epochs=2, resume=True, gradient_weight=0.2)
        self.run_training(epochs=2, resume=True)
        _, optimizer, resumed = load_checkpoint(args.output_dir / "last.npz")
        self.assertEqual(resumed["epoch"], 2)
        self.assertEqual(int(optimizer["step"]), 4)

    def test_reject_missing_labels_disabled_actions_and_action_mismatch(self):
        with np.load(self.args.gradient_labels, allow_pickle=False) as source:
            arrays = dict(source)
        stale = self.root / "wrong_actions.npz"
        arrays["actions"] += 0.2
        np.savez(stale, **arrays)
        for i, options in enumerate((dict(gradient_labels=None), dict(action_mode="none"),
                                     dict(gradient_labels=stale))):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.run_training(output_dir=self.root / ("invalid_" + str(i)), **options)

    def test_joint_selection_and_gradient_metrics(self):
        path = self.root / "joint_selection"
        options = dict(output_dir=path, selection="joint")
        self.run_training(**options)
        self.run_training(**options, epochs=2, resume=True)
        _, _, best = load_checkpoint(path / "best.npz")
        history = read_jsonl(path / "history.jsonl")
        for entry in history:
            metrics = entry["validation"]
            report = metrics["gradient_alignment"]
            self.assertGreater(report["instruction_swap"]["pairs"], 0)
            self.assertEqual(report["overall"]["count"], sum(v["count"] for v in report["by_role"].values()))
            expected = metrics["macro_type_target_loss"] + self.args.gradient_weight * (1 - report["overall"]["mean_cosine"])
            self.assertAlmostEqual(metrics["joint_loss"], expected)
        self.assertAlmostEqual(best["best_joint_loss"], min(h["validation"]["joint_loss"] for h in history), delta=1e-6)
        with self.assertRaisesRegex(ValueError, "unmasked"):
            evaluate(self.args.preferences_dir, self.args.features, path / "best.npz",
                     ablate_actions=True, gradient_labels=self.args.gradient_labels)


if __name__ == "__main__":
    unittest.main()
