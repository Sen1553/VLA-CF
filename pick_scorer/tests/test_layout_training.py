"""Exercise the offline layout path, keeping simulator and pi0.5 calls synthetic."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval import build_layout_aug as aug
from eval import test_estimate_pick_jacobian as calibration
from pick_scorer import layout_features
from pick_scorer.alignment import GradientLabels
from pick_scorer.build_gradient_labels import build_gradient_labels
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import load_checkpoint
from pick_scorer.common import read_jsonl
from pick_scorer.data import PairIndex
from pick_scorer.evaluate import evaluate
from pick_scorer.tests.test_training import synthetic_cache
from pick_scorer.train import Args, train


def add_layout_facts(path):
    with h5py.File(path, "r+") as handle:
        for g in handle["data"].values():
            facts = ["(on {} floor_slot_{})".format(obj, i)
                     for i, obj in enumerate(g["object_names"].asstr()[:])]
            g.attrs["bddl_file_content"] = "(:init " + " ".join(facts) + ")"
    return path


def replay(env, group, config, w, stacks, **kw):
    t = w["window_start"]
    names = group["object_names"].asstr()[:].tolist()
    original = group["label_evidence/object_positions"][t]
    new = original.copy()
    a, b = [names.index(s[0]) for s in stacks]
    new[[a, b]] = new[[b, a]]
    return dict(object_names=names, image=group["image"][t] + 1, wrist_image=group["wrist_image"][t] + 1,
                original_goals=original, goals=new, endpoint=group["obs/ee_pos"][t + 5],
                actions=group["actions"][t:t + 5], diagnostics={})


class LayoutTrainingTest(unittest.TestCase):
    def test_replay_resume_export_and_training(self):
        f = calibration.JacobianReplayTest()
        original = f.source
        f.source = lambda suite: add_layout_facts(original(suite))
        self.addCleanup(f.doCleanups)
        f.setUp()
        root, out, main, labels = [f.root / name for name in ("layout", "extra.h5", "base.h5", "rivals.npz")]
        work = ["--work-dir", str(root)]
        with contextlib.redirect_stdout(io.StringIO()):
            f.plan()
            f.cli("replay", "--split", "train")
            f.check_fit()
            build_gradient_labels(f.work, f.pref, labels, include_distractors=True)
            synthetic_cache(f.pref, main)
            with h5py.File(main, "r+") as h:
                meta = json.loads(h.attrs["encoder_json"])
                meta.update(config_name="fixture", pool_grid=8)
                h.attrs["encoder_json"] = json.dumps(meta)
            pool = {"libero_cf_object/01-fixture.bddl": "object"}
            with patch.object(aug.layout_plan, "_pick_pool", return_value=pool):
                aug.main(["plan", *work, "--jacobian-dir", str(f.work), "--preferences-dir", str(f.pref),
                          "--inits-per-task", "1"])
            spec = aug.load_plan(root)
            self.assertEqual(len(spec["rows"]), 2)
            with patch.object(aug.player, "_make_env", side_effect=f.factory), \
                    patch.object(aug.layout_replay, "replay_window", side_effect=replay) as sim:
                with patch.object(aug.layout_replay, "replay_window",
                                  side_effect=aug.player.ReplayMismatch("original_penetration")):
                    aug.main(["replay", *work, "--limit", "1"])
                first, second = list(aug.cases(root, spec))
                self.assertEqual(first[1]["status"], "skipped")
                self.assertIsNone(second[1])
                # Recreate the original format with no contact policy metadata.
                old = {k: v for k, v in first[1].items() if k not in ("contact_policy", "contact_failures")}
                aug.calibration._save(root / (aug._stem(first[0]) + ".json"), old)
                aug.main(["replay", *work, "--retry-skipped"])
                aug.main(["replay", *work, "--retry-skipped"])
                first, second = list(aug.cases(root, spec))
                self.assertEqual(first[1]["status"], "complete")
                self.assertIsNone(second[1])
                self.assertEqual(sim.call_count, 1)
                with self.assertRaisesRegex(ValueError, "Pending layout"):
                    layout_features.export(root, f.pref, main, f.root, out)
                aug.main(["replay", *work])
                aug.main(["replay", *work])
                self.assertEqual(sim.call_count, 2)
            with patch.object(layout_features, "Pi05Encoder") as encoder:
                encoder.return_value.metadata = meta
                encoder.return_value.encode.side_effect = InterruptedError
                with self.assertRaises(InterruptedError):
                    layout_features.export(root, f.pref, main, f.root, out)
                encoder.return_value.encode.side_effect = None
                encoder.return_value.encode.return_value = np.eye(4, 8), np.ones(4, bool)
                layout_features.export(root, f.pref, main, f.root, out)
        cache, index = FeatureCache(main, f.pref), PairIndex(f.pref, "train")
        supervision = GradientLabels(labels, cache, include_distractors=True)
        extra = layout_features.LayoutCache(out, index, cache, supervision)
        batch = extra.fetch([0, 0])
        self.assertEqual(batch["actions"].shape, (8, 5, 7))
        np.testing.assert_array_equal(batch["actions"][0], batch["actions"][2])
        self.assertFalse(np.allclose(batch["gradient_target"][0], batch["gradient_target"][2]))
        self.assertTrue(np.all(batch["gradient_distractor_mask"].sum(axis=1) == 2))
        args = Args(f.pref, main, f.root / "C", epochs=1, batch_size=4, steps_per_epoch=1,
                    width=8, heads=2, layers=1, state_mode="none", gradient_labels=labels,
                    gradient_weight=.1, layout_features=out, distractor_rho=.5)
        with contextlib.redirect_stdout(io.StringIO()):
            train(args)
            best = args.output_dir / "best.npz"
            metrics = evaluate(f.pref, main, best, gradient_labels=labels, include_distractors=True)[0]["metrics"]
        self.assertGreater(metrics["gradient_alignment"]["distractors"]["count"], 0)
        settings = load_checkpoint(best)[2]["training_config"]["gradient_alignment"]
        self.assertEqual(settings["layout"]["groups"], 2)
        self.assertEqual(settings["distractor_rho"], .5)
        history = read_jsonl(args.output_dir / "history.jsonl")[0]
        self.assertTrue(np.isfinite(history["train_layout_cosine"]))
        self.assertAlmostEqual(history["train_loss"], history["train_preference_loss"] +
                               args.gradient_weight * history["train_gradient_loss"], places=5)
        with h5py.File(out, "r+") as h:
            h["actions"][0, 0, 0] += 0.03
        with self.assertRaisesRegex(ValueError, "actions differ"):
            layout_features.LayoutCache(out, index, cache, supervision)
        _, done = next(aug.cases(root, spec))
        with (root / done["frame"]).open("ab") as frame:
            frame.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Invalid paired layout"):
            list(aug.cases(root, spec))
