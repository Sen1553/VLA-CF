"""Offline task holdouts, including source HDF5 reload and feature provenance."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_preference_dataset import PreferenceDataset
from eval.test_build_pick_preferences import write_source
from pick_scorer import export_features
from pick_scorer.cache import FeatureCache
from pick_scorer.common import preference_fingerprint, read_jsonl
from pick_scorer.data import PairIndex
from pick_scorer.holdout import combine
from pick_scorer.tests.test_data import IndexFixture


OBJECT = "libero_cf_object/03-pick_object.bddl"
SPATIAL = "libero_cf_spatial/03-pick_bowl.bddl"
OOD = "libero_cf_ood/05-pick_cup.bddl"


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


class HoldoutTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "folds" / "joint"

    def source(self, name, task, legacy_task=False):
        raw, pref = self.root / (name + ".hdf5"), self.root / name
        write_source(raw)
        with h5py.File(raw, "r+") as f:
            for group in f["data"].values():
                group.attrs.update(scene_id=name, task_key=task,
                                   split_group_id=name + "/" + str(group.attrs["init_state_id"]))
        with contextlib.redirect_stdout(io.StringIO()):
            build_pick_preferences(Args(raw, output_dir=pref))
        if legacy_task:
            for name in ("episodes", "windows"):
                rows = read_jsonl(pref / (name + ".jsonl"))
                for row in rows:
                    row.pop("task_key", None)
                write_rows(pref / (name + ".jsonl"), rows)
            windows = read_jsonl(pref / "windows.jsonl")
            write_rows(pref / "vlm_votes.jsonl", (dict(task=task, window_id=w["window_id"]) for w in windows))
        return pref

    def test_held_out_task_in_test_only_with_real_source_and_mock_encoder(self):
        obj = self.source("obj", OBJECT)
        spatial = self.source("spatial", SPATIAL, legacy_task=True)
        original = preference_fingerprint(spatial)
        report = combine([obj, spatial], self.out, ["spatial:3"])
        self.assertEqual(original, preference_fingerprint(spatial))
        ds = PreferenceDataset(self.out)
        self.assertEqual(len(ds.validate_sources(check_hash=True)), 2)
        self.assertEqual(ds.manifest["sampling_policy"], "task_target_v1")
        self.assertEqual(report["held_out_tasks"], [SPATIAL])
        self.assertEqual(len(ds.pair_ids("test")), len(PreferenceDataset(spatial).pair_ids()))
        for split in ("train", "validation"):
            self.assertEqual(ds.pair_ids(split), PreferenceDataset(obj).pair_ids(split))
        for name in ("episodes", "windows", "matches", "pairs"):
            rows = read_jsonl(self.out / (name + ".jsonl"))
            self.assertEqual({r["original_split"] for r in rows if r["split"] == "test"},
                             {"train", "validation", "test"})
            for r in rows:
                self.assertEqual(r["task_key"] == SPATIAL, r["split"] == "test")
                if r["task_key"] == OBJECT:
                    self.assertEqual(r["split"], r["original_split"])
        self.assertTrue(ds.pair_ids("test", "cross_trajectory"))
        features = self.root / "features.hdf5"
        with patch.object(export_features, "Pi05Encoder") as pi, contextlib.redirect_stdout(io.StringIO()):
            pi.return_value.metadata = {"discrete_state_input": False}
            pi.return_value.encode.return_value = (np.ones((2, 4), np.float32), np.ones(2, bool))
            export_features.export_features(export_features.Args(
                self.out, "mock", features, splits=("train", "validation", "test")))
        cache = FeatureCache(features, self.out)
        for split in ("train", "validation", "test"):
            cache.require_index(PairIndex(self.out, split))
        self.assertEqual(cache.fit_normalization(PairIndex(self.out, "train"))["unique_windows"],
                         len(PairIndex(obj, "train").windows))

    def index(self, name, task, split="train"):
        fixture = IndexFixture(self.root / name)
        a = fixture.window(name + "_a", group=name, split=split, source=name)
        b = fixture.window(name + "_b", group="same_reset", split=split, source=name, target="object_b")
        a["task_key"] = b["task_key"] = task
        fixture.pair(name + "_swap", a)
        fixture.pair(name + "_cross", a, b, "cross_trajectory")
        fixture.manifest["sources"] = [{"source_id": name, "sha256": "0" * 64,
                                       "path": name + ".hdf5", "size_bytes": 0}]
        fixture.write()
        write_rows(fixture.directory / "episodes.jsonl", (
            {k: w[k] for k in ("source_id", "trajectory_id", "split_group_id", "scene_id", "split")}
            for w in fixture.windows))
        return fixture.directory

    def test_shared_reset_on_negative_side_drops_whole_pair(self):
        report = combine([self.index("spatial", SPATIAL), self.index("ood", OOD)], self.out, [OOD])
        self.assertEqual(report["pairs_by_task"][SPATIAL]["excluded_shared_reset"], 1)
        self.assertEqual(report["split_counts"]["test"]["cross_by_task"], {OOD: 1})
        self.assertEqual(report["split_counts"]["train"]["cross_by_task"], {})
        self.assertEqual(PreferenceDataset(self.out).pair_ids("train"), ["spatial_swap"])
        self.assertEqual(len(PairIndex(self.out, "train").matches), 2)
        self.assertEqual(len(PairIndex(self.out, "test").pair_rows), 2)

    def test_motion_priority_survives_merge_and_mixed_policies_are_rejected(self):
        inputs = [self.index("obj", OBJECT), self.index("spatial", SPATIAL)]
        for i, directory in enumerate(inputs):
            manifest = directory / "manifest.json"
            config = json.loads(manifest.read_text(encoding="utf-8"))
            config.update(sampling_policy="task_target_v1", pair_sampling="motion_priority_v1")
            manifest.write_text(json.dumps(config), encoding="utf-8")
            pairs = read_jsonl(directory / "pairs.jsonl")
            write_rows(directory / "pairs.jsonl", (dict(row, sampling={"tier": "close"}) for row in pairs))
            if i == 0:
                with self.assertRaisesRegex(ValueError, "pair_sampling"):
                    combine(inputs, self.out)
                self.assertFalse(self.out.exists())
        report = combine(inputs, self.out, [SPATIAL])
        self.assertEqual(report["pair_sampling"], "motion_priority_v1")
        self.assertTrue(PairIndex(self.out, "train").priority_sampling["enabled"])
        test = PairIndex(self.out, "test")
        self.assertFalse(test.priority_sampling["enabled"])
        self.assertTrue(all(p["sampling"]["tier"] == "close" for p in test.pair_rows))

    def test_joint_without_holdout_preserves_splits_and_protects_source_test(self):
        inputs = [self.index("obj", OBJECT), self.index("spatial", SPATIAL, "test")]
        report = combine(inputs, self.out)
        self.assertFalse(report["held_out_tasks"])
        self.assertEqual(PreferenceDataset(self.out).pair_ids("train"), ["obj_swap"])
        self.assertEqual(PreferenceDataset(self.out).pair_ids("test"), ["spatial_swap", "spatial_cross"])
        with self.assertRaises(FileExistsError):
            combine(inputs, self.out)

    def test_reject_overlapping_unknown_and_cross_task_indices(self):
        index = self.index("ood", OOD)
        with self.assertRaisesRegex(ValueError, "Unknown or ambiguous"):
            combine([index], self.out, ["object:05"])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            combine([index, index], self.out)
        windows = read_jsonl(index / "windows.jsonl")
        windows[0]["task_key"] = SPATIAL
        write_rows(index / "windows.jsonl", windows)
        with self.assertRaisesRegex(ValueError, "task"):
            combine([index], self.out, ["ood:05"])
        self.assertFalse(self.out.exists())
