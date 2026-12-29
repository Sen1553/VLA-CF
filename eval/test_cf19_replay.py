"""CF19 selection, branch signs, real CPU scorer gradients and resumable fake physics."""

import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import cf19_replay as exp
from eval import test_estimate_pick_jacobian as fixture
from pick_scorer.build_gradient_labels import build_gradient_labels
from pick_scorer.checkpoint import save_checkpoint
from pick_scorer.common import file_sha256


class CF19ReplayTest(unittest.TestCase):
    def test_instance_selection_keeps_prompt_aliases_separate(self):
        task = next(t for t in exp._targets() if t.startswith("libero_cf_object/07-"))
        window = dict(source_id="source", trajectory_id="demo", window_start=0,
                      split_group_id="init", collection_prompt="pick ketchup", task_key=task,
                      trajectory_picked_object_id="milk_1")
        matches = {k: dict(window_id="w", match_id=k, scoring_object_id=k + "_1",
                           scoring_prompt="pick up " + k) for k in ("milk", "ketchup", "butter")}
        pairs = [dict(pair_type="instruction_swap", positive_match_id="milk", negative_match_id=k,
                      pair_id=k) for k in ("ketchup", "butter")]
        index = SimpleNamespace(pair_rows=pairs, matches=matches, windows={"w": window})
        labels = SimpleNamespace(row=dict(milk=0, ketchup=1, butter=2), valid=[True, True, True])
        selected = exp._select(index, labels)
        self.assertEqual(len(selected), 1)
        self.assertFalse(selected[0][1]["exact_prompt"])
        window["collection_prompt"] = "pick up ketchup"
        self.assertTrue(exp._select(index, labels)[0][1]["exact_prompt"])
        labels.valid[1] = False
        self.assertEqual(exp._select(index, labels), [])

    def test_requested_is_alternate_and_xy_sign_is_reversed(self):
        def result(x, relative):
            return dict(endpoint_m=[x, 0., 0.], relative_xy_mm=relative, distractor_mm=x * 1000)

        results = dict(original=result(.1, 5.), full=result(.102, 1.),
                       full_random=result(.101, 3.), full_swapped=result(.099, 7.))
        data = dict(goals=np.array([[0., 0., 0.], [.3, 0., 0.]]), branches={"full": .05, "original": 0.})
        v = exp._measure({"full": {"cosine": 1.}}, data, results, "full")
        self.assertAlmostEqual(v["absolute_xy_gain_mm"], 2.)
        self.assertAlmostEqual(v["relative_xy_gain_mm"], 4.)
        self.assertAlmostEqual(v["relative_xy_vs_random_mm"], 2.)
        self.assertAlmostEqual(v["relative_xy_vs_swapped_mm"], 6.)
        self.assertAlmostEqual(v["positive_xy"], 1.)

    def test_state_aggregation_and_exclusions(self):
        cases = [dict(status="complete", split_group_id=group,
                      metrics={m: dict(x=value + i) for i, m in enumerate(exp.MODELS)})
                 for group, value in (("a", 0), ("a", 0), ("b", 6))]
        report = exp._stats(cases + [dict(status="skipped", reason="x"), dict(status="pending")])
        self.assertEqual(report["requested"], 5)
        self.assertEqual(report["skipped"], {"x": 1})
        self.assertEqual(report["initial_states"], 2)
        self.assertEqual(report["window_mean"]["full"]["x"], 2.)
        self.assertEqual(report["state_mean"]["full"]["x"], 3.)
        self.assertEqual(report["state_mean"]["aligned_minus_full"]["x"], 1.)

    def test_export_check_resume_and_reject_changed_inputs(self):
        try:
            import jax
        except ModuleNotFoundError:
            self.skipTest("Export requires the scorer environment")
        from pick_scorer.model import ScorerConfig, init_params
        from pick_scorer.tests.test_training import synthetic_cache
        from pick_scorer.inference import PickScorer

        f = fixture.JacobianReplayTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        source = f.source("object")
        task = next(t for t in exp._targets() if t.startswith("libero_cf_object/07-"))
        with h5py.File(source, "r+") as h:
            for group in h["data"].values():
                group.attrs.update(task_key=task, requested_object_id="ketchup_1",
                                   collection_prompt="pick up the ketchup and place it in the basket",
                                   pick_matches_prompt=int(group.attrs["actual_picked_object_id"] == "ketchup_1"))
        out = f.root / "output"
        features, labels = f.root / "features.hdf5", f.root / "labels.npz"
        full, aligned = f.root / "full.npz", f.root / "aligned.npz"
        stream = io.StringIO()
        self.enter_redirect = contextlib.redirect_stdout(stream)
        self.enter_redirect.__enter__()
        self.addCleanup(self.enter_redirect.__exit__, None, None, None)
        with patch.object(f, "source", return_value=source):
            f.plan()
        f.cli("replay", "--split", "train")
        f.check_fit()
        f.restored.clear()
        synthetic_cache(f.pref, features)
        build_gradient_labels(f.work, f.pref, labels)
        cache = exp.FeatureCache(features, f.pref)
        norm = cache.fit_normalization(exp.PairIndex(f.pref, "train"))
        config = ScorerConfig(8, 4, width=8, heads=2, layers=1, state_mode="none")
        for i, filename in enumerate((full, aligned)):
            train = {} if i == 0 else {"gradient_alignment": {"labels_sha256": file_sha256(labels), "weight": .1}}
            save_checkpoint(filename, init_params(config, jax.random.PRNGKey(i)), {}, dict(
                epoch=1, model_config=vars(config), normalization=norm, training_config=train,
                encoder=cache.encoder_metadata, training_cache_sha256=cache.sha256,
                preferences_fingerprint=cache.fingerprint))
        with self.assertRaisesRegex(ValueError, "expected 9999"):
            exp.export(out, f.pref, features, labels, full, aligned, expected_count=9999)
        with self.assertRaisesRegex(ValueError, "Full/Aligned"):
            exp.export(out, f.pref, features, labels, aligned, full)
        exp.export(out, f.pref, features, labels, full, aligned, batch_size=3)
        plan, _ = exp._load(out)
        row = plan["rows"][0]
        self.assertEqual(plan["text_mismatches"], {})
        self.assertEqual(row["distractor_object_id"], "ketchup_1")
        self.assertEqual(row["target_object_id"], "milk_1")
        self.assertEqual(row["task"], "object07")
        batch = cache.fetch([row["requested_match_id"]])
        wanted = PickScorer(aligned).action_gradient(**batch)[0, :, :2]
        np.testing.assert_allclose(wanted, row["aligned"]["requested"], rtol=2e-4, atol=1e-5)
        count = len(plan["rows"])
        self.assertGreater(count, 1)
        self.assertEqual(exp.replay(out, check=True), {"validated": count})
        self.assertFalse(f.restored)
        with self.assertRaisesRegex(ValueError, "planned task"):
            exp.replay(out, task="unplanned")
        self.assertEqual(exp.replay(out, task="object07", limit=1, env_factory=f.factory)["complete"], 1)
        self.assertEqual(len(f.restored), 7)
        with self.assertRaisesRegex(ValueError, "pending"):
            exp.summary(out)
        partial = exp.summary(out, allow_partial=True)
        self.assertEqual(partial["overall"]["pending"], count - 1)
        f.force_mismatch = True
        exp.replay(out, limit=1, env_factory=f.factory)
        self.assertEqual(exp.summary(out, allow_partial=True)["overall"]["skipped"], {"history_mismatch": 1})
        f.force_mismatch = False
        exp.replay(out, retry_skipped=True, env_factory=f.factory)
        self.assertEqual(exp.replay(out, env_factory=f.factory), {"cached_complete": count})
        self.assertEqual(exp.summary(out)["overall"]["complete"], count)
        self.assertTrue((out / "summary.csv").is_file())
        with h5py.File(source, "r+") as h:
            h["data/demo_0/image"][0] = 0
        with self.assertRaisesRegex(ValueError, "HDF5 differs"):
            exp.replay(out, check=True)


if __name__ == "__main__":
    unittest.main()
