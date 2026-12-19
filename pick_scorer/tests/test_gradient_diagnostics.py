"""CPU checks using synthetic prefix features and the real scorer head."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import h5py
import jax
import numpy as np

from eval.test_build_pick_preferences import write_source
from eval.build_pick_preferences import Args, build_pick_preferences
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import save_checkpoint
from pick_scorer.common import file_sha256, read_json, read_jsonl
from pick_scorer.data import PairIndex
from pick_scorer.gradient_diagnostics import _perturbations, _xyz_metrics, diagnose, main
from pick_scorer.inference import PickScorer
from pick_scorer.model import ScorerConfig, init_params
from pick_scorer.tests.test_training import synthetic_cache


class PerturbationTest(unittest.TestCase):
    def test_xyz_only_norm_bounds_and_random_control_at_limits(self):
        actions = np.zeros((5, 7))
        actions[0, :2] = [0.999, -1.0]
        actions[:, 6] = 1.02  # An untouched raw gripper command may exceed the XYZ limit.
        target, distractor = np.ones((5, 3)), -np.ones((5, 3))
        variants = _perturbations(actions, target, distractor, 0.05, 1.0, np.random.default_rng(1))
        delta = {}
        for key, command in variants.items():
            adjusted = np.asarray(command)
            self.assertLessEqual(np.max(np.abs(adjusted[:, :3])), 1)
            np.testing.assert_array_equal(adjusted[:, 3:], actions[:, 3:])
            delta[key] = adjusted - actions
            self.assertLessEqual(np.linalg.norm(delta[key]), 0.05 + 1e-10)
        for key in ("matched", "alternate"):
            self.assertGreater(np.linalg.norm(delta[key]), 0)
            self.assertAlmostEqual(np.linalg.norm(delta[key]), np.linalg.norm(delta[key + "_random"]))
        self.assertGreater(delta["matched"][0, 1], 0)
        self.assertEqual(delta["alternate"][0, 1], 0)
        self.assertNotAlmostEqual(np.linalg.norm(delta["matched"]), np.linalg.norm(delta["alternate"]))
        actions[0, 0] = 1.1
        with self.assertRaisesRegex(ValueError, "Recorded XYZ"):
            _perturbations(actions, target, distractor, 0.05, 1.0, np.random.default_rng(1))

    def test_direct_step_is_independent_of_the_other_instruction(self):
        actions = np.zeros((5, 7))
        v = np.ones((5, 3))
        same = _perturbations(actions, v, v, 0.05, 1.0, np.random.default_rng(1))
        zero = _perturbations(actions, v, v * 0, 0.05, 1.0, np.random.default_rng(1))
        self.assertAlmostEqual(np.linalg.norm(same["matched"]), 0.05)
        self.assertEqual(same["matched"], same["alternate"])
        self.assertEqual(same["matched"], zero["matched"])
        self.assertEqual(zero["alternate"], zero["original"])
        self.assertEqual(zero["alternate_random"], zero["original"])

    def test_cosine_compares_raw_gradients_and_handles_zero(self):
        v = np.ones((5, 3))
        equal = _xyz_metrics(v, v)
        self.assertAlmostEqual(equal["raw_cosine"], 1.0)
        self.assertIsNone(_xyz_metrics(v, v * 0)["raw_cosine"])

    def test_refuse_bad_options_before_reading_files(self):
        for kwargs in ({"split": "train"}, {"step_norm": 0}, {"xyz_limit": 1.1}, {"seed": -1},
                       {"step_norm": np.nan}, {"step_norm": 0.05, "xyz_limit": 0.01}, {"batch_size": 0},
                       {"object_pair": ["milk_1", "milk_1"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                diagnose(None, None, None, **kwargs)


class GradientDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.pref = self.directory / "preferences"
        raw = self.directory / "pick.hdf5"
        write_source(raw)
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(raw, output_dir=self.pref))
        self.features = self.directory / "cache.hdf5"
        synthetic_cache(self.pref, self.features)
        self.cache = FeatureCache(self.features, self.pref)
        self.norm = self.cache.fit_normalization(PairIndex(self.pref, "train"))
        self.swaps = [row for row in PairIndex(self.pref, "validation").pair_rows
                      if row["pair_type"] == "instruction_swap"]
        self.checkpoint = self.directory / "best.npz"

    def make_checkpoint(self, action_mode="full", fingerprint=None):
        config = ScorerConfig(8, 4, width=8, heads=2, layers=1, state_mode="none", action_mode=action_mode)
        save_checkpoint(self.checkpoint, init_params(config, jax.random.PRNGKey(5)), {},
                        {"epoch": 2, "model_config": vars(config), "normalization": self.norm,
                         "encoder": self.cache.encoder_metadata,
                         "preferences_fingerprint": fingerprint or self.cache.fingerprint})

    def test_direct_gradient_matches_finite_difference_of_single_score(self):
        self.make_checkpoint()
        scorer = PickScorer(self.checkpoint)
        row = self.swaps[0]
        batch = self.cache.fetch([row["positive_match_id"], row["negative_match_id"]])
        pos = batch["context"][:1], batch["context_mask"][:1]
        state, actions = batch["state"][:1], batch["actions"][:1]
        grad = np.asarray(scorer.action_gradient(*pos, state, actions))
        joint = np.asarray(scorer.action_gradient(batch["context"], batch["context_mask"],
                                                  batch["state"], batch["actions"]))
        np.testing.assert_allclose(grad, joint[:1], rtol=1e-4, atol=1e-5)
        self.assertEqual(grad.shape, (1, 5, 7))
        i = np.unravel_index(np.abs(grad).argmax(), grad.shape)
        self.assertGreater(abs(grad[i]), 1e-5)
        delta = np.zeros_like(actions)
        delta[i] = 1e-5

        def single_score(a):
            return float(scorer(*pos, state, a)[0])

        estimate = (single_score(actions + delta) - single_score(actions - delta)) / (2 * delta[i])
        np.testing.assert_allclose(estimate, grad[i], rtol=0.03, atol=0.005)

    def test_cli_exports_one_bounded_replay_per_swap_and_excludes_padding(self):
        self.make_checkpoint()
        output, replay = self.directory / "diagnostics.json", self.directory / "replay.jsonl"
        argv = ["--preferences-dir", str(self.pref), "--features", str(self.features),
                "--checkpoint", str(self.checkpoint), "--batch-size", "3",
                "--output", str(output), "--replay-output", str(replay)]
        with contextlib.redirect_stdout(io.StringIO()):
            main(argv)
        with self.assertRaises(FileExistsError):
            main(argv)
        report, rows = read_json(output), read_jsonl(replay)
        self.assertEqual(report["overall"]["pairs"], len(self.swaps))
        self.assertEqual(sum(g["pairs"] for g in report["by_phase"].values()), len(rows))
        self.assertEqual(report["state_mode"], "none")
        for key in ("matched", "alternate"):
            self.assertGreater(report["overall"][key + "_nonzero_rate"], 0)
        self.assertEqual([row["pair_id"] for row in rows], [row["pair_id"] for row in self.swaps])
        cache_batch = self.cache.fetch([p["positive_match_id"] for p in self.swaps])
        for row, original in zip(rows, cache_batch["actions"]):
            self.assertEqual(row["checkpoint_sha256"], file_sha256(self.checkpoint))
            self.assertEqual(row["source_sha256"], file_sha256(self.directory / "pick.hdf5"))
            self.assertEqual(row["preferences_fingerprint"], self.cache.fingerprint)
            self.assertNotEqual(row["target_prompt"], row["distractor_prompt"])
            self.assertEqual(row["schema"], "pick_gradient_replay_v2")
            self.assertEqual(set(row["actions"]), {"original", "matched", "alternate", "matched_random",
                                                   "alternate_random"})
            np.testing.assert_array_equal(row["actions"]["original"], original)
            for command in row["actions"].values():
                np.testing.assert_array_equal(np.asarray(command)[:, 3:], original[:, 3:])

    def test_over_limit_is_in_gradient_statistics_but_not_replayed(self):
        self.make_checkpoint()
        index = PairIndex(self.pref, "validation")
        window = next(p["positive_window_id"] for p in self.swaps
                      if index.matches[p["positive_match_id"]]["scoring_object_id"] == "milk_1")
        with h5py.File(self.features, "r+") as handle:
            for i, key in enumerate(handle["window_ids"].asstr()[:]):
                if key == window:
                    handle["actions"][i, 2, 1] = -1.125
        options = dict(object_pair=["ketchup_1", "milk_1"], batch_size=3)
        plain, rows = diagnose(self.pref, self.features, self.checkpoint, **options)
        report, replay = diagnose(self.pref, self.features, self.checkpoint, include_replay=True, **options)
        self.assertEqual(report["overall"], plain["overall"])
        self.assertEqual(report["overall"]["pairs"], 3)
        self.assertEqual(set(report["by_target"]), {"ketchup_1", "milk_1"})
        stats = report["replay"]
        self.assertEqual((stats["requested_pairs"], stats["exported_pairs"], stats["skipped_pairs"]), (3, 2, 1))
        self.assertEqual(stats["skipped_windows"], 1)
        self.assertEqual(stats["max_abs_xyz"], 1.125)
        skip, = stats["skipped"]
        self.assertEqual((skip["window_id"], skip["step"], skip["axis"], skip["value"]), (window, 2, "y", -1.125))
        self.assertEqual([r["pair_id"] for r in replay], [r["pair_id"] for r in rows if r["window_id"] != window])

    def test_all_over_limit_saves_diagnostics_and_refuses_empty_plan(self):
        self.make_checkpoint()
        with h5py.File(self.features, "r+") as handle:
            handle["actions"][:, 1, 0] = 1.01
        output, replay = self.directory / "diagnostics.json", self.directory / "replay.jsonl"
        argv = ["--preferences-dir", str(self.pref), "--features", str(self.features),
                "--checkpoint", str(self.checkpoint), "--output", str(output), "--replay-output", str(replay)]
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "No replayable windows"):
            main(argv)
        stats = read_json(output)["replay"]
        self.assertEqual(stats["exported_pairs"], 0)
        self.assertEqual(stats["skipped_pairs"], len(self.swaps))
        self.assertEqual(stats["skipped_windows"], len({r["positive_window_id"] for r in self.swaps}))
        self.assertFalse(replay.exists())

    def test_no_action_model_retains_zero_gradients_and_undefined_cosines(self):
        self.make_checkpoint("none")
        report, rows = diagnose(self.pref, self.features, self.checkpoint, batch_size=3, include_replay=True)
        for key in ("matched", "alternate"):
            self.assertEqual(report["overall"][key + "_nonzero_rate"], 0)
        self.assertEqual(report["overall"]["cosine_valid_pairs"], 0)
        self.assertIsNone(report["overall"]["mean_raw_cosine"])
        for row in rows:
            for command in row["actions"].values():
                self.assertEqual(command, row["actions"]["original"])

    def test_rejects_mismatched_provenance_and_tampered_swap(self):
        self.make_checkpoint(fingerprint="wrong_index")
        with self.assertRaisesRegex(ValueError, "provenance"):
            diagnose(self.pref, self.features, self.checkpoint)
        self.make_checkpoint()
        with h5py.File(self.features, "r+") as handle:
            i = self.cache.match_ids.index(self.swaps[0]["negative_match_id"])
            handle["actions"][i, 0, 1] += 0.1
        with self.assertRaisesRegex(ValueError, "instruction_swap sides differ"):
            diagnose(self.pref, self.features, self.checkpoint)


if __name__ == "__main__":
    unittest.main()
