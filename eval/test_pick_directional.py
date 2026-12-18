"""Directional labels from clean queries and their paired scorer inputs."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from eval.build_pick_preferences import Args, build_pick_preferences
from eval.pick_preference_dataset import PreferenceDataset
from eval.pick_preference_pairs import assign_splits, build_pairs
from eval.pick_window_labels import DirectionalConfig, _directional_evidence
from eval.test_build_pick_preferences import read_rows, write_source
from eval.test_pick_instruction_catalog import _episodes
from eval.test_pick_preference_pairs import catalog, window


class DirectionalTest(unittest.TestCase):
    def measure(self, end, centers, target="a"):
        return _directional_evidence(np.zeros(3), np.array(end), np.array(centers),
                                     list("abc"[:len(centers)]), target, 0.002)

    def test_separate_rivals_and_vertical_motion(self):
        # b is better aligned but so close we would pass it. c makes more
        # distance progress. The winning object must beat both rivals.
        evidence, why = self.measure([0, 0, .1], [[0, 0, .3], [0, .008, .055], [0, .18, .24]])
        self.assertEqual(why, "ambiguous_motion")
        self.assertEqual(evidence["cosine_rival"], "b")
        self.assertEqual(evidence["progress_rival"], "c")
        evidence, why = self.measure([0, 0, .1], [[0, 0, .3], [0, 0, -.3]])
        self.assertFalse(why)
        self.assertAlmostEqual(evidence["target_cosine"], 1.)
        self.assertAlmostEqual(evidence["relative_progress_m"], .2)
        self.assertAlmostEqual(evidence["projected_margin_m"], .2)

    def test_neither_measure_can_rescue_the_other(self):
        centers = [[.06, 0, 0], [.24, .18, 0]]
        for target in ("a", "b"):
            evidence, why = self.measure([.1, 0, 0], centers, target)
            self.assertLess(evidence["cosine_margin"] * evidence["relative_progress_m"], 0.)
            self.assertEqual(why, "local_target_not_confirmed")

    def test_ties_stationary_and_retreats_abstain(self):
        centers = [[.2, .1, 0], [.2, -.1, 0]]
        for end in ([0, 0, 0], [.001, 0, 0], [.05, 0, 0], [-.1, .005, 0]):
            evidence, why = self.measure(end, centers)
            self.assertTrue(why)
            json.dumps(evidence, allow_nan=False)
        self.assertEqual(self.measure([.1, 0, 0], [[0, 0, 0], [.2, 0, 0]])[1],
                         "undefined_object_direction")
        with self.assertRaises(ValueError):
            DirectionalConfig(0.).validate()

    def test_default_index_uses_window_start_and_global_pick_without_tail_or_stage_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "picks.hdf5", Path(tmp) / "prefs"
            write_source(source)
            with h5py.File(source, "r+") as handle:
                # Milk was picked, but the first query actually reaches toward ketchup.
                g = handle["data/demo_0"]
                g["obs/ee_pos"][5] = [.35, 0., 0.]
                # A moving target cannot fake progress in a stationary window.
                g = handle["data/demo_2"]
                g["obs/ee_pos"][5] = g["obs/ee_pos"][0]
                g["label_evidence/object_positions"][5, 0] = g["obs/ee_pos"][0]
                # One wrong-object grasp must veto every window of this episode.
                g = handle["data/demo_4"]
                g["label_evidence/grasp_contact"][13, 1] = True
            with contextlib.redirect_stdout(io.StringIO()):
                report = build_pick_preferences(Args(source, output_dir=out))
            dataset = PreferenceDataset(out)
            self.assertNotIn("phase_sampling_weights", dataset.manifest)
            self.assertIsNone(report["target_selection"])
            self.assertEqual(report["episode_exclusions"], {"multiple_grasp_targets": 1})
            rows = read_rows(out, "windows")
            reasons = {(r["trajectory_id"], r["window_start"]): r["abstain_reason"] for r in rows}
            self.assertEqual(reasons["demo_0", 0], "insufficient_target_progress")
            self.assertEqual(reasons["demo_2", 0], "insufficient_motion")
            self.assertEqual(reasons["demo_1", 10], "grasp_or_pick_window")
            self.assertTrue(all(r["window_target_object"] == r["trajectory_picked_object_id"]
                                and r["phase"] == "directed_motion" and r["label_weight"] == 1.
                                for r in rows if r["selected_for_training"]))
            for kind in ("instruction_swap", "cross_trajectory"):
                ids = dataset.pair_ids(pair_type=kind)
                self.assertTrue(ids)
                sample = dataset.load_pair(ids[0])["positive"]["inputs"]
                self.assertEqual(sample["actions"].shape, (5, 7))
                self.assertNotIn("evidence", sample)

    def test_same_reset_preferred_and_layout_variants_do_not_mix(self):
        rows = [window(str(i), target, phase="directed_motion", window_start=start,
                       scene_variant_id=variant, split_group_id=group)
                for i, (target, start, variant, group) in enumerate([
                    ("a", 5, "one", "reset"), ("b", 15, "one", "reset"),
                    ("b", 5, "one", "other"), ("b", 5, "two", "reset")])]
        catalogs = {"one": catalog("a", "b"), "two": catalog("b")}
        _, pairs, _ = build_pairs(rows, catalogs, min_train_trajectories=1, max_cross_negatives=1)
        self.assertEqual([p["negative_window_id"] for p in pairs if p["positive_window_id"] == "0"
                          and p["pair_type"] == "cross_trajectory"], ["1"])
        self.assertTrue(all("3" not in (p["negative_window_id"], p["positive_window_id"]) for p in pairs))

    def test_held_out_ood_prompt_cannot_supply_a_training_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "ood.hdf5", Path(tmp) / "prefs"
            write_source(source)
            task = list(_episodes("ood"))[1].attrs
            # A known layout now describes the replacement anchor from BDDL
            # alone. Simulate a missing relation to exercise the alias fallback.
            task["bddl_file_content"] = task["bddl_file_content"].replace(
                "main_table_between_plate_ramekin_region", "main_table_unmapped_region")
            names = ["coke_1", "akita_black_bowl_1", "akita_black_bowl_2", "cookies_1"]
            with h5py.File(source, "r+") as f:
                splits = assign_splits([dict(scene_id=task["scene_id"], split_group_id=g.attrs["split_group_id"])
                                        for g in f["data"].values()])
                for g in f["data"].values():
                    g.attrs.update(task)
                    g["object_names"][:] = names
                    target = names[g.attrs["repeat_id"]]
                    g.attrs.update(actual_picked_object_id=target, first_picked_object_id=target)
                    if splits[g.attrs["split_group_id"]] == "validation":
                        g.attrs.update(requested_object_id=names[1],
                                       collection_prompt="pick up the black bowl between the plate and the coke can")
            with contextlib.redirect_stdout(io.StringIO()):
                build_pick_preferences(Args(source, output_dir=out))
            manifest = PreferenceDataset(out).manifest
            variant, = manifest["catalogs"]
            self.assertIn(names[1], manifest["candidate_objects"][variant])
            self.assertNotIn(names[1], manifest["catalogs"][variant])


if __name__ == "__main__":
    unittest.main()
