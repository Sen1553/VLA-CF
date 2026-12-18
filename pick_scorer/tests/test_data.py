"""Index/sampler checks using JSON indices and intentionally absent HDF5 files."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from pick_scorer.data import PairIndex


class IndexFixture:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = {
            "schema": "libero_cf_pick_preferences_v1", "run_status": "complete",
            "sources": [
                {"source_id": source, "path": "missing/{}.hdf5".format(source),
                 "sha256": "0" * 64, "size_bytes": 123}
                for source in ("source_train", "source_test", "source_second")
            ],
        }
        self.windows = []
        self.matches = []
        self.pairs = []

    def window(self, name, trajectory=None, target="object_a", phase="approach",
               scene="scene_1", split="train", source="source_train", query=0,
               group=None):
        trajectory = trajectory or name
        row = {
            "window_id": name, "source_id": source, "trajectory_id": trajectory,
            "policy_query_id": query, "window_start": query * 5, "window_length": 5,
            "scene_id": scene, "split_group_id": group or "{}:{}:{}:{}".format(
                split, scene, source, trajectory), "split": split,
            "label_status": "auto_labeled", "phase": phase,
            "window_target_object": target, "label_weight": 1.0,
            # The authoritative source path must come from the manifest.
            "source_file": "old/stale/source.hdf5",
        }
        self.windows.append(row)
        return row

    def pair(self, name, positive, negative=None, pair_type="instruction_swap"):
        negative = positive if negative is None else negative
        positive_target = positive["window_target_object"]
        negative_target = "other_object" if pair_type == "instruction_swap" else positive_target
        for side, window, scoring_target, label in (
            ("positive", positive, positive_target, 1),
            ("negative", negative, negative_target, 0),
        ):
            self.matches.append({
                "match_id": name + "_" + side, "window_id": window["window_id"],
                "split": window["split"], "scene_id": window["scene_id"],
                "scoring_object_id": scoring_target,
                "scoring_prompt": "pick up " + scoring_target,
                "match_label": label, "label_weight": 1.0,
            })
        row = {
            "pair_id": name, "pair_type": pair_type,
            "split": positive["split"], "scene_id": positive["scene_id"],
            "positive_match_id": name + "_positive", "negative_match_id": name + "_negative",
            "positive_window_id": positive["window_id"], "negative_window_id": negative["window_id"],
        }
        self.pairs.append(row)
        return row

    def write(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        for name in ("windows", "matches", "pairs"):
            text = "".join(json.dumps(row) + "\n" for row in getattr(self, name))
            (self.directory / (name + ".jsonl")).write_text(text, encoding="utf-8")


class PairIndexTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.fixture = IndexFixture(self.temporary.name)

    def hierarchy(self):
        fixture = self.fixture
        a0 = fixture.window("a0", trajectory="long")
        a1 = fixture.window("a1", trajectory="long", query=1)
        b0 = fixture.window("b0", trajectory="short")
        c0 = fixture.window("c0", phase="grasp")
        d0 = fixture.window("d0", target="object_b")
        e0 = fixture.window("e0", scene="scene_2")
        fixture.pair("a0_pair", a0)
        for number in range(3):
            fixture.pair("a1_pair_{}".format(number), a1)
        for window in (b0, c0, d0, e0):
            fixture.pair(window["window_id"] + "_pair", window)
        x0 = fixture.window("x0", trajectory="cross_positive")
        for number in range(2):
            negative = fixture.window("n{}".format(number), target="object_b")
            fixture.pair("cross_{}".format(number), x0, negative, "cross_trajectory")
        test = fixture.window("test_window", source="source_test", split="test")
        fixture.pair("test_pair", test)
        fixture.write()
        return PairIndex(fixture.directory, "train")

    @staticmethod
    def weights_by_id(index):
        return dict(zip((row["pair_id"] for row in index.pair_rows), index.sampling_weights))

    def test_exact_hierarchical_weights(self):
        index = self.hierarchy()
        expected = {"a0_pair": 1 / 48, "b0_pair": 1 / 24, "c0_pair": 1 / 12,
                    "d0_pair": 1 / 6, "e0_pair": 1 / 6,
                    "cross_0": 1 / 4, "cross_1": 1 / 4}
        expected.update({"a1_pair_{}".format(number): 1 / 144 for number in range(3)})
        self.assertEqual(set(expected), set(self.weights_by_id(index)))
        for pair_id, weight in self.weights_by_id(index).items():
            self.assertAlmostEqual(weight, expected[pair_id], places=14)
        self.assertEqual(index.sampling_weights.dtype, np.dtype("float64"))
        self.assertAlmostEqual(index.sampling_weights.sum(), 1.0, places=14)
        self.assertTrue(np.all(index.sampling_weights > 0))

    def test_task_balance_even_with_shared_scene_and_one_task_without_cross(self):
        f = self.fixture
        f.manifest["sampling_policy"] = "task_target_v1"
        a = f.window("a")
        b = f.window("b", target="object_b")
        c = f.window("c")
        a["task_key"] = b["task_key"] = "spatial"
        c["task_key"] = "ood"
        f.pair("swap_a", a)
        f.pair("swap_b", b)
        f.pair("cross_a", a, b, "cross_trajectory")
        f.pair("swap_c1", c)
        f.pair("swap_c2", c)
        f.write()
        self.assertEqual(self.weights_by_id(PairIndex(f.directory, "train")),
                         {"swap_a": .125, "swap_b": .125, "cross_a": .25, "swap_c1": .25, "swap_c2": .25})

    def phase_index(self):
        self.fixture.manifest["phase_sampling_weights"] = {
            "target_selection": 0.45, "approach": 0.35, "pregrasp": 0.15, "grasp": 0.05}
        self.fixture.write()
        return PairIndex(self.fixture.directory, "train")

    def priority_index(self, split="train"):
        self.fixture.manifest.update(sampling_policy="task_target_v1", pair_sampling="motion_priority_v1")
        for row in self.fixture.windows:
            row.setdefault("task_key", "task1")
        self.fixture.write()
        return PairIndex(self.fixture.directory, split)

    def test_motion_priority_preserves_task_type_target_mass_and_reports_exposure(self):
        f = self.fixture
        a = f.window("a")
        b = f.window("b", target="object_b")
        other = f.window("other")
        other["task_key"] = "task2"
        for tier in ("standard", "weak", "close", "reversal"):
            f.pair(tier, a)["sampling"] = {"tier": tier, "static_wrong_supported": tier == "reversal"}
        f.pair("b", b)["sampling"] = {"tier": "standard", "static_wrong_supported": False}
        f.pair("other", other)["sampling"] = {"tier": "close", "static_wrong_supported": False}
        f.pair("cross", a, b, "cross_trajectory")["sampling"] = {"tier": "weak"}
        index = self.priority_index()
        weights = self.weights_by_id(index)
        self.assertEqual((weights["b"], weights["other"], weights["cross"]), (.125, .5, .25))
        for tier, factor in {"standard": 1, "weak": .5, "close": 4, "reversal": 6}.items():
            self.assertAlmostEqual(weights[tier], .125 * factor / 11.5)
        stats = index.priority_sampling["by_type"]["instruction_swap"]
        self.assertAlmostEqual(stats["before"]["reversal"], .125 / 4 / .75)
        self.assertAlmostEqual(stats["after"]["reversal"], weights["reversal"] / .75)
        self.assertEqual(stats["flags"]["static_wrong_supported"]["after"], stats["after"]["reversal"])
        self.assertEqual(stats["count"]["close"], 2)
        json.dumps(index.priority_sampling, allow_nan=False)
        self.assertTrue(all(match["label_weight"] == 1.0 for match in index.matches.values()))

    def test_motion_priority_caps_total_window_mass_and_boosts_cross_trajectory(self):
        f = self.fixture
        negative = f.window("negative", target="object_b")
        rare = f.window("rare")
        for i in range(4):
            other = f.window("other_{}".format(i), target="object_b")
            f.pair("rare_{}".format(i), rare, other, "cross_trajectory")["sampling"] = {"tier": "reversal"}
        for i in range(9):
            name = "normal_{}".format(i)
            f.pair(name, f.window(name), negative, "cross_trajectory")["sampling"] = {"tier": "standard"}
        index = self.priority_index()
        stats = index.priority_sampling["by_type"]["cross_trajectory"]
        self.assertAlmostEqual(stats["before"]["reversal"], .1)
        self.assertAlmostEqual(stats["after"]["reversal"], .3)
        self.assertTrue(np.all(index.sampling_weights > 0))
        draws = index.make_batch_indices(64, 500, 7)
        self.assertAlmostEqual(np.mean(draws < 4), .3, delta=.02)

    def test_motion_priority_disabled_for_validation_and_test(self):
        f = self.fixture
        for split in ("validation", "test"):
            for tier in ("reversal", "weak"):
                name = split + tier
                f.pair(name, f.window(name, split=split))["sampling"] = {"tier": tier}
            index = self.priority_index(split)
            self.assertFalse(index.priority_sampling["enabled"])
            np.testing.assert_array_equal(index.sampling_weights, [.5, .5])
        self.assertEqual(self.priority_index().priority_sampling["by_type"], {})

    def test_motion_priority_rejects_invalid_policy_and_invalid_evidence(self):
        f = self.fixture
        pair = f.pair("first", f.window("first"))
        for value in (None, {}, {"tier": "bogus"}, {"tier": "close", "start_gap_mm": float("nan")},
                      {"tier": "standard", "close_start": 1}):
            pair["sampling"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "sampling"):
                self.priority_index()
        f.manifest["pair_sampling"] = "future"
        f.write()
        with self.assertRaisesRegex(ValueError, "pair_sampling"):
            PairIndex(f.directory, "train")

    def test_phase_prior_preserves_type_and_target_balance_over_available_phases(self):
        fixture = self.fixture
        for phase in ("target_selection", "approach", "pregrasp", "grasp"):
            fixture.pair(phase, fixture.window(phase, phase=phase))
        other = fixture.window("other", target="object_b")
        fixture.pair("other", other)
        fixture.pair("cross", fixture.windows[1], other, "cross_trajectory")
        index = self.phase_index()
        weights = self.weights_by_id(index)
        for phase, prior in index.phase_sampling["requested"].items():
            self.assertAlmostEqual(weights[phase], prior / 4)
        self.assertAlmostEqual(weights["other"], 0.25)
        self.assertAlmostEqual(weights["cross"], 0.50)
        self.assertAlmostEqual(index.phase_sampling["expected"]["approach"], 0.75 + 0.35 / 4)

    def test_rare_selection_cap_uses_unique_windows_and_proportional_redistribution(self):
        fixture = self.fixture
        early = fixture.window("early", phase="target_selection")
        for i in range(12):
            fixture.pair("early_{}".format(i), early)
        for i in range(19):
            name = "later_{}".format(i)
            fixture.pair(name, fixture.window(name, phase="approach" if i < 10 else "grasp"))
        index = self.phase_index()
        expected = index.phase_sampling["expected"]
        self.assertAlmostEqual(expected["target_selection"], 3 / 20)
        self.assertAlmostEqual(expected["approach"], 0.85 * (0.35 / 0.40))
        self.assertAlmostEqual(expected["grasp"], 0.85 * (0.05 / 0.40))
        self.assertNotIn("pregrasp", expected)
        self.assertAlmostEqual(sum(expected.values()), 1.0)
        for i in range(12):
            self.assertAlmostEqual(self.weights_by_id(index)["early_{}".format(i)], 3 / 20 / 12)

    def test_rare_short_trajectory_also_obeys_window_limit(self):
        fixture = self.fixture
        fixture.pair("short", fixture.window("short"))
        for i in range(9):
            name = "long_{}".format(i)
            fixture.pair(name, fixture.window(name, trajectory="long", query=i))
        weights = self.weights_by_id(self.phase_index())
        self.assertAlmostEqual(weights["short"], 0.3)
        self.assertAlmostEqual(weights["long_0"], 0.7 / 9)

    def test_invalid_phase_prior_or_paired_common_prefix_is_rejected(self):
        fixture = self.fixture
        window = fixture.window("first")
        fixture.pair("first", window)
        for prior in ([], {}, {"other": 1}, {"approach": float("nan")}, {"approach": -1}, {"approach": True}):
            with self.subTest(prior=prior):
                fixture.manifest["phase_sampling_weights"] = prior
                fixture.write()
                with self.assertRaisesRegex(ValueError, "phase_sampling_weights"):
                    PairIndex(fixture.directory, "train")
        window["phase"] = "common_prefix"
        with self.assertRaisesRegex(ValueError, "common_prefix"):
            self.phase_index()

    def test_long_positive_trajectory_has_same_mass_as_short_one(self):
        index = self.hierarchy()
        weights = self.weights_by_id(index)
        long_mass = weights["a0_pair"] + sum(weights["a1_pair_{}".format(i)] for i in range(3))
        self.assertAlmostEqual(long_mass, weights["b0_pair"])
        self.assertAlmostEqual(weights["a0_pair"], sum(weights["a1_pair_{}".format(i)] for i in range(3)))

    def test_additional_negatives_do_not_inflate_positive_window(self):
        before = self.hierarchy()
        positive = next(row for row in self.fixture.windows if row["window_id"] == "x0")
        for number in range(8):
            negative = self.fixture.window("extra_negative_{}".format(number), target="object_b")
            self.fixture.pair("extra_cross_{}".format(number), positive, negative, "cross_trajectory")
        self.fixture.write()
        after = PairIndex(self.fixture.directory, "train")
        before_weights = self.weights_by_id(before)
        for row, weight in zip(after.pair_rows, after.sampling_weights):
            if row["pair_type"] == "instruction_swap":
                self.assertAlmostEqual(weight, before_weights[row["pair_id"]])
            else:
                self.assertAlmostEqual(weight, 0.05)
        self.assertAlmostEqual(sum(w for row, w in zip(after.pair_rows, after.sampling_weights)
                                   if row["positive_window_id"] == "x0"), 0.5)

    def test_public_references_and_unique_windows_are_split_local(self):
        index = self.hierarchy()
        self.assertEqual(len(index.pair_rows), 10)
        for rows in (index.pair_rows, index.matches.values(), index.windows.values()):
            self.assertTrue(all(row["split"] == "train" for row in rows))
        unique = list(index.iter_unique_windows())
        self.assertEqual(len(unique), 9)
        self.assertEqual({row["window_id"] for row in unique}, set(index.windows))
        self.assertTrue({"n0", "n1"}.issubset(index.windows))
        self.assertNotIn("test_window", index.windows)
        self.assertEqual(set(index.source_manifest), {"source_train"})
        self.assertEqual(set(index.source_paths), {"source_train"})
        self.assertEqual(index.source_paths["source_train"],
                         self.fixture.directory / "missing" / "source_train.hdf5")
        unique[0]["phase"] = "modified"
        self.assertNotEqual(index.windows[unique[0]["window_id"]]["phase"], "modified")

    def test_test_pairs_cannot_change_train_weights(self):
        before = self.hierarchy()
        test = next(row for row in self.fixture.windows if row["window_id"] == "test_window")
        for number in range(20):
            self.fixture.pair("extra_test_{}".format(number), test)
        self.fixture.write()
        after = PairIndex(self.fixture.directory, "train")
        self.assertEqual(before.pair_rows, after.pair_rows)
        np.testing.assert_array_equal(before.sampling_weights, after.sampling_weights)
        self.assertEqual(len(PairIndex(self.fixture.directory, "test").pair_rows), 21)

    def test_pair_metadata_describes_positive_side(self):
        index = self.hierarchy()
        pair = next(row for row in index.pair_rows if row["pair_id"] == "cross_0")
        window = index.windows[pair["positive_window_id"]]
        self.assertEqual(pair["positive_target_object"], "object_a")
        self.assertEqual(pair["phase"], "approach")
        self.assertEqual(pair["positive_source_id"], "source_train")
        self.assertEqual(pair["positive_trajectory_id"], "cross_positive")
        self.assertEqual(pair["positive_split_group_id"], window["split_group_id"])
        self.assertEqual(pair["pair_type"], "cross_trajectory")

    def test_missing_sources_are_not_opened(self):
        self.hierarchy()
        with mock.patch("eval.pick_preference_dataset.h5py.File", side_effect=AssertionError("HDF5 access")):
            index = PairIndex(self.fixture.directory, "train")
            list(index.iter_unique_windows())
            index.make_batch_indices(4, 3, 17)
        self.assertFalse(any(path.exists() for path in index.source_paths.values()))

    def test_batch_sampling_is_deterministic_and_does_not_use_global_rng(self):
        index = self.hierarchy()
        global_before = np.random.get_state()
        result = index.make_batch_indices(16, 10, 43)
        self.assertEqual(result.shape, (10, 16))
        self.assertTrue(np.issubdtype(result.dtype, np.integer))
        self.assertTrue(np.all((result >= 0) & (result < len(index.pair_rows))))
        np.testing.assert_array_equal(result, index.make_batch_indices(16, 10, 43))
        self.assertFalse(np.array_equal(result, index.make_batch_indices(16, 10, 44)))
        global_after = np.random.get_state()
        self.assertEqual(global_before[0], global_after[0])
        np.testing.assert_array_equal(global_before[1], global_after[1])
        self.assertEqual(global_before[2:], global_after[2:])
        expected = np.random.default_rng(43).choice(len(index.pair_rows), size=(10, 16),
                                                     replace=True, p=index.sampling_weights)
        np.testing.assert_array_equal(result, expected)

    def test_invalid_split_and_batch_sizes_are_rejected(self):
        index = self.hierarchy()
        with self.assertRaisesRegex(ValueError, "split"):
            PairIndex(self.fixture.directory, "dev")
        for invalid in (0, -1, 1.5, True, "2"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    index.make_batch_indices(invalid, 1, 0)
                with self.assertRaisesRegex(ValueError, "num_batches"):
                    index.make_batch_indices(1, invalid, 0)
        self.assertEqual(index.make_batch_indices(np.int64(2), np.int64(3), 0).shape, (3, 2))

    def test_empty_split_can_be_inspected_but_not_sampled(self):
        self.hierarchy()
        index = PairIndex(self.fixture.directory, "validation")
        self.assertEqual(index.pair_rows, [])
        self.assertEqual(index.matches, {})
        self.assertEqual(index.windows, {})
        self.assertEqual(index.source_manifest, {})
        self.assertEqual(list(index.iter_unique_windows()), [])
        self.assertEqual(index.sampling_weights.shape, (0,))
        with self.assertRaisesRegex(ValueError, "empty validation"):
            index.make_batch_indices(1, 1, 0)

    def test_duplicate_and_broken_references_are_validated(self):
        self.hierarchy()
        original = copy.deepcopy(self.fixture.pairs)
        self.fixture.pairs.append(copy.deepcopy(self.fixture.pairs[0]))
        self.fixture.write()
        with self.assertRaisesRegex(ValueError, "duplicate pair_id"):
            PairIndex(self.fixture.directory, "train")
        self.fixture.pairs = original
        self.fixture.pairs[0]["negative_match_id"] = "missing_match"
        self.fixture.write()
        with self.assertRaisesRegex(ValueError, "unknown reference"):
            PairIndex(self.fixture.directory, "train")

    def test_incomplete_manifest_is_rejected(self):
        self.hierarchy()
        self.fixture.manifest["run_status"] = "running"
        self.fixture.write()
        with self.assertRaisesRegex(ValueError, "run_status must be complete"):
            PairIndex(self.fixture.directory, "train")

    def test_missing_positive_phase_is_rejected(self):
        self.hierarchy()
        del self.fixture.windows[0]["phase"]
        self.fixture.write()
        with self.assertRaisesRegex(ValueError, "positive window needs a nonempty phase"):
            PairIndex(self.fixture.directory, "train")

    def test_source_id_is_part_of_positive_trajectory_identity(self):
        fixture = self.fixture
        first = fixture.window("first", trajectory="demo_0")
        second = fixture.window("second", trajectory="demo_0", query=1)
        other_source = fixture.window("other_source", trajectory="demo_0", source="source_second")
        fixture.pair("first_pair", first)
        fixture.pair("second_pair", second)
        fixture.pair("other_source_pair", other_source)
        fixture.write()
        weights = self.weights_by_id(PairIndex(fixture.directory, "train"))
        self.assertAlmostEqual(weights["first_pair"], 0.25)
        self.assertAlmostEqual(weights["second_pair"], 0.25)
        self.assertAlmostEqual(weights["other_source_pair"], 0.5)

    def test_same_context_action_is_a_separate_balanced_type(self):
        fixture = self.fixture
        positive = fixture.window("positive", group="shared")
        negative = fixture.window("negative", target="object_b", group="shared")
        positive["context_key"] = negative["context_key"] = "shared_context"
        fixture.pair("same", positive, negative, "same_context_action")
        for number in range(4):
            fixture.pair("swap_{}".format(number), positive)
        fixture.write()
        weights = self.weights_by_id(PairIndex(fixture.directory, "train"))
        self.assertAlmostEqual(weights["same"], 0.5)
        for number in range(4):
            self.assertAlmostEqual(weights["swap_{}".format(number)], 0.125)


if __name__ == "__main__":
    unittest.main()
