"""Check filtered rankings and gradient attribution on a three-target fixture."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

import h5py
import jax
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.test_build_pick_preferences import write_source
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import save_checkpoint
from pick_scorer.common import read_json, read_jsonl
from pick_scorer.data import PairIndex
from pick_scorer.evaluate import evaluate, main
from pick_scorer.inference import PickScorer
from pick_scorer.model import ScorerConfig, init_params
from pick_scorer.reporting import pair_fingerprint
from pick_scorer.tests.test_training import synthetic_cache


class ObjectPairEvaluationTest(unittest.TestCase):
    objects = ("milk_1", "ketchup_1")

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        raw, cls.pref, cls.features = cls.root / "data.h5", cls.root / "pref", cls.root / "features.h5"
        write_source(raw)
        with h5py.File(raw, "r+") as h:
            for demo in h["data"].values():
                demo.attrs.update(collection_prompt="pick up the milk and place it in the basket",
                                  requested_object_id="milk_1",
                                  pick_matches_prompt=int(demo.attrs["actual_picked_object_id"] == "milk_1"))
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(raw, output_dir=cls.pref))
        synthetic_cache(cls.pref, cls.features)
        cls.index = PairIndex(cls.pref, "validation")
        cls.cache = cache = FeatureCache(cls.features, cls.pref)
        cls.checkpoint, cls.labels = cls.root / "best.npz", cls.root / "labels.npz"
        config = ScorerConfig(8, 4, width=8, heads=2, layers=1, state_mode="none")
        save_checkpoint(cls.checkpoint, init_params(config, jax.random.PRNGKey(5)), {},
                        dict(epoch=2, model_config=vars(config), encoder=cache.encoder_metadata,
                             normalization=cache.fit_normalization(PairIndex(cls.pref, "train")),
                             preferences_fingerprint=cache.fingerprint))
        rows = list(cls.index.matches.values())
        ids = [r["match_id"] for r in rows]
        batch = cache.fetch(ids)
        grad = np.asarray(PickScorer(cls.checkpoint).action_gradient(**batch))[..., :2]
        unit = grad / np.linalg.norm(grad, axis=(1, 2), keepdims=True)
        # Every matched gradient gets -1, every alternate +1. This catches
        # accidentally measuring the actual pick instead of the command.
        signs = np.array([1 - 2 * r["match_label"] for r in rows], dtype=np.float32)
        meta = dict(schema="pick_gradient_labels_v1", preferences_fingerprint=cache.fingerprint,
                    horizon=5, axes="xy", order="step_then_axis", units="raw_command",
                    method="full", splits=["validation"], plan_id="test", model_sha256="test", settings={})
        np.savez(cls.labels, metadata_json=json.dumps(meta), match_ids=ids,
                 window_ids=[r["window_id"] for r in rows], splits=["validation"] * len(rows),
                 scoring_object_ids=[r["scoring_object_id"] for r in rows],
                 actions=batch["actions"], directions=unit * signs[:, None, None], valid=np.ones(len(ids), bool))

    def test_only_requested_swaps_and_actual_collection_gradient(self):
        output = self.root / "report.json"
        argv = ["evaluate", "--preferences-dir", str(self.pref), "--features", str(self.features),
                "--checkpoint", str(self.checkpoint), "--gradient-labels", str(self.labels),
                "--object-pair", *reversed(self.objects), "--batch-size", "4", "--output", str(output)]
        with mock.patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()) as stdout:
            main()
        self.assertIn("Collection alternate", stdout.getvalue())
        data = read_json(output)
        records = read_jsonl(self.root / "report_pairs.jsonl")
        self.assertEqual(data["pair_set_sha256"], pair_fingerprint(records))
        metrics = data["metrics"]
        self.assertEqual(set(metrics["by_pair_type"]), {"instruction_swap"})
        self.assertEqual(metrics["object_pair"], dict(object_ids=sorted(self.objects), split_swaps=6,
                         selected_swaps=3, windows=3, matches=6, initial_states=1, trajectories=2))
        report = metrics["gradient_alignment"]
        self.assertEqual(report["overall"]["count"], 6)
        self.assertEqual(report["instruction_swap"]["pairs"], 3)
        self.assertEqual(set(report["by_alternate_target"]), set(self.objects))
        self.assertEqual(report["by_actual_target"]["milk_1"]["count"], 2)
        self.assertEqual(report["by_alternate_target"]["milk_1"]["count"], 1)
        branches = report["by_collection_branch"]
        self.assertEqual({pid for side in branches.values() for pid in side["pair_ids"]},
                         {r["pair_id"] for r in records})
        self.assertEqual([branches[k]["pairs"] for k in ("matched", "alternate", "neither")], [2, 1, 0])
        self.assertAlmostEqual(branches["alternate"]["mean_cosine"], 1., places=5)
        self.assertAlmostEqual(branches["matched"]["mean_cosine"], -1., places=5)

    def test_full_split_validation_and_partial_labels(self):
        args = self.pref, self.features, self.checkpoint
        with np.load(self.labels) as z:
            arrays = dict(z)
        labels = self.root / "modified.npz"
        # This action belongs to a third object, excluded from the report.
        third = np.flatnonzero(arrays["scoring_object_ids"] == "salad_dressing_1")[0]
        actions = arrays["actions"].copy()
        actions[third] += 1.
        np.savez(labels, **dict(arrays, actions=actions))
        with self.assertRaisesRegex(ValueError, "cached raw actions"):
            evaluate(*args, object_pair=self.objects, gradient_labels=labels)
        arrays["valid"][np.flatnonzero(arrays["scoring_object_ids"] == "milk_1")[0]] = False
        arrays["directions"][~arrays["valid"]] = 0.
        np.savez(labels, **arrays)
        result, _ = evaluate(*args, object_pair=self.objects, gradient_labels=labels, batch_size=4)
        report = result["metrics"]["gradient_alignment"]
        self.assertEqual((report["overall"]["count"], report["total_matches"]), (5, 6))
        self.assertEqual(report["instruction_swap"]["pairs"], 2)
        self.assertEqual(sum(v["pairs"] for v in report["by_collection_branch"].values()), 2)
        full, _ = evaluate(*args, gradient_labels=labels, batch_size=4)
        self.assertNotIn("object_pair", full["metrics"])
        self.assertNotIn("by_collection_branch", full["metrics"]["gradient_alignment"])
        self.assertEqual(full["metrics"]["count"], len(self.index.pair_rows))
        self.assertNotEqual(full["pair_set_sha256"], result["pair_set_sha256"])

    def test_empty_or_duplicate_ids(self):
        for pair in (("milk_1", "milk_1"), ("milk_1", "other")):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                evaluate(self.pref, self.features, self.checkpoint, object_pair=pair)

    def test_preference_only_and_mismatched_cached_swap(self):
        report, _ = evaluate(self.pref, self.features, self.checkpoint, object_pair=self.objects)
        self.assertNotIn("gradient_alignment", report["metrics"])
        self.assertEqual(report["metrics"]["count"], 3)
        copied = self.root / "tampered.h5"
        shutil.copyfile(self.features, copied)
        milk = next(k for k, m in self.index.matches.items() if m["scoring_object_id"] == "milk_1")
        with h5py.File(copied, "r+") as cache:
            cache["state"][self.cache.match_ids.index(milk), 0] += 0.1
        with self.assertRaisesRegex(ValueError, "sides differ in state"):
            evaluate(self.pref, copied, self.checkpoint, object_pair=self.objects)


if __name__ == "__main__":
    unittest.main()
