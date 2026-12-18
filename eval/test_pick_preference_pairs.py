"""Standard-library tests for split isolation and preference references."""

from collections import Counter, defaultdict
import copy
import json
import unittest

from eval.pick_preference_pairs import assign_splits, build_pairs


def window(identifier, target, scene="scene", split="train", phase="pregrasp", **extra):
    row = {
        "window_id": identifier, "source_id": "source_" + scene,
        "trajectory_id": "trajectory_" + identifier, "scene_id": scene,
        "split_group_id": scene + "/group_" + identifier, "split": split,
        "phase": phase, "window_target_object": target, "label_weight": 0.7,
    }
    row.update(extra)
    return row


def catalog(*targets):
    return {target: "pick up the " + target for target in targets}


class AssignSplitsTest(unittest.TestCase):
    def test_distinct_groups_are_split_with_scene_local_floors(self):
        groups = [{"scene_id": scene, "split_group_id": "{}/{}".format(scene, number)}
                  for scene, count in (("large", 50), ("small", 3))
                  for number in range(count)]
        result = assign_splits(groups + groups[:10])
        self.assertEqual(len(result), 53)
        self.assertEqual(Counter(value for key, value in result.items() if key.startswith("large/")),
                         {"train": 35, "validation": 5, "test": 10})
        self.assertEqual(Counter(value for key, value in result.items() if key.startswith("small/")),
                         {"train": 2, "test": 1})
        self.assertEqual(result, assign_splits(list(reversed(groups))))
        self.assertNotEqual(result, assign_splits(groups, seed=8))

    def test_rejects_invalid_fractions_and_cross_scene_group(self):
        for train, validation in ((-0.1, 0.1), (1.1, 0), (0.7, 0.4),
                                  (float("nan"), 0), (0.5, float("inf")), (True, 0)):
            with self.subTest(train=train, validation=validation), self.assertRaises(ValueError):
                assign_splits([], train, validation)
        with self.assertRaisesRegex(ValueError, "multiple scenes"):
            assign_splits([{"scene_id": "a", "split_group_id": "shared"},
                           {"scene_id": "b", "split_group_id": "shared"}])
        self.assertEqual(assign_splits([]), {})
        self.assertEqual(assign_splits([{"scene_id": "a", "split_group_id": "one"}], 0, 0),
                         {"one": "test"})


class PreferencePairsTest(unittest.TestCase):
    def setUp(self):
        self.catalogs = {"scene": catalog("a", "b", "c")}
        self.rows = [window("{}{}".format(target, index), target)
                     for target in "abc" for index in range(2)]

    def test_nearby_negative_windows_rotate_without_overriding_shared_initial_state(self):
        rows = [window(k, k[0], window_start=0) for k in ("a1", "a2", "b1", "b2")]
        motions = {r["window_id"]: dict(start=[0.001 if r["window_id"] == "b2" else 0.0, 0.0, 0.0],
                                         grip=[0.0, 0.0], closed=False, objects={"a": [1.0], "b": [0.0]})
                   for r in rows}

        def negatives():
            pairs = build_pairs(rows, self.catalogs, motions=motions, max_cross_negatives=1)[1]
            return [p["negative_window_id"] for p in pairs
                    if p["pair_type"] == "cross_trajectory" and p["positive_window_id"].startswith("a")]

        self.assertEqual(negatives(), ["b1", "b2"])
        rows[1]["split_group_id"] = rows[2]["split_group_id"]
        self.assertEqual(negatives(), ["b1", "b1"])

    def test_multiclass_counts_labels_and_bounded_target_rotation(self):
        matches, pairs, report = build_pairs(self.rows, self.catalogs)
        self.assertEqual(report["active_objects"], {"scene": ["a", "b", "c"]})
        self.assertEqual(len(matches), 18)
        self.assertEqual(sum(row["match_label"] for row in matches), 6)
        self.assertEqual(Counter(pair["pair_type"] for pair in pairs),
                         {"instruction_swap": 12, "cross_trajectory": 12})
        windows = {row["window_id"]: row for row in self.rows}
        match_by_id = {row["match_id"]: row for row in matches}
        negatives = defaultdict(set)
        for pair in pairs:
            positive = match_by_id[pair["positive_match_id"]]
            negative = match_by_id[pair["negative_match_id"]]
            self.assertEqual((positive["match_label"], negative["match_label"]), (1, 0))
            self.assertEqual(positive["window_id"], pair["positive_window_id"])
            self.assertEqual(negative["window_id"], pair["negative_window_id"])
            if pair["pair_type"] == "instruction_swap":
                self.assertEqual(pair["positive_window_id"], pair["negative_window_id"])
                self.assertNotEqual(positive["scoring_prompt"], negative["scoring_prompt"])
            else:
                self.assertEqual(positive["scoring_prompt"], negative["scoring_prompt"])
                negatives[pair["positive_window_id"]].add(
                    windows[pair["negative_window_id"]]["window_target_object"])
        for row in self.rows:
            self.assertEqual(negatives[row["window_id"]], set("abc") - {row["window_target_object"]})
        self.assertEqual(len({pair["pair_id"] for pair in pairs}), len(pairs))
        json.dumps(report, allow_nan=False)

    def test_validation_and_test_never_activate_cross_classes(self):
        rows = [window("a0", "a"), window("a1", "a"), window("b0", "b")]
        rows += [window("{}_{}".format(split, i), "b", split=split)
                 for split in ("validation", "test") for i in range(4)]
        matches, pairs, report = build_pairs(rows, self.catalogs)
        self.assertEqual(report["active_objects"]["scene"], ["a"])
        self.assertEqual({row["window_id"] for row in matches}, {r["window_id"] for r in rows})
        self.assertEqual(len(pairs), 2 * len(rows))
        self.assertEqual({p["pair_type"] for p in pairs}, {"instruction_swap"})
        self.assertEqual(report["counts"]["unsupported_windows"], 0)
        self.assertEqual(report["scenes"]["scene"]["train_trajectory_counts"]["b"], 1)
        self.assertTrue(any("no cross_trajectory" in value for value in report["warnings"]))

    def test_class_support_counts_source_trajectory_not_windows(self):
        rows = [window("a0", "a", trajectory_id="shared", split_group_id="scene/g"),
                window("a1", "a", trajectory_id="shared", split_group_id="scene/g"),
                window("b0", "b", source_id="file0", trajectory_id="demo_0"),
                window("b1", "b", source_id="file1", trajectory_id="demo_0")]
        _, _, report = build_pairs(rows, self.catalogs)
        self.assertEqual(report["active_objects"]["scene"], ["b"])
        self.assertEqual(report["scenes"]["scene"]["train_trajectory_counts"], {"a": 1, "b": 2, "c": 0})

    def test_coverage_counts_distinct_trajectories_and_initial_states_per_target_and_split(self):
        rows = [
            window("a0", "a", trajectory_id="repeat0", split_group_id="scene/train0"),
            window("a0_tail", "a", trajectory_id="repeat0", split_group_id="scene/train0", phase="grasp"),
            window("a1", "a", trajectory_id="repeat1", split_group_id="scene/train0"),
            window("a2", "a", source_id="another_file", trajectory_id="repeat0", split_group_id="scene/train1"),
            window("b0", "b", split_group_id="scene/train2"),
            window("va0", "a", split="validation", trajectory_id="va", split_group_id="scene/val0"),
            window("va0_tail", "a", split="validation", trajectory_id="va", split_group_id="scene/val0"),
            window("vb0", "b", split="validation", split_group_id="scene/val1"),
            window("vb1", "b", split="validation", split_group_id="scene/val1"),
            window("ta0", "a", split="test", split_group_id="scene/test0"),
        ]
        _, _, report = build_pairs(rows, self.catalogs)
        scene = report["scenes"]["scene"]
        self.assertEqual(scene["active_objects"], ["a"])
        self.assertEqual(scene["train_trajectory_counts"], {"a": 3, "b": 1, "c": 0})
        self.assertEqual(scene["train_initial_state_counts"], {"a": 2, "b": 1, "c": 0})
        expected = {
            "train": ({"a": 3, "b": 1, "c": 0}, {"a": 2, "b": 1, "c": 0}),
            "validation": ({"a": 1, "b": 2, "c": 0}, {"a": 1, "b": 1, "c": 0}),
            "test": ({"a": 1, "b": 0, "c": 0}, {"a": 1, "b": 0, "c": 0}),
        }
        for split, (trajectories, initial_states) in expected.items():
            self.assertEqual(scene["split_counts"][split]["trajectory_counts_by_target"], trajectories)
            self.assertEqual(scene["split_counts"][split]["initial_state_counts_by_target"], initial_states)
        json.dumps(report, allow_nan=False)

    def test_coverage_for_empty_splits_and_scenes_is_zero_filled(self):
        _, _, report = build_pairs([window("a0", "a")],
                                   {"scene": catalog("a", "b"), "empty": catalog("a", "b")})
        for split in ("validation", "test"):
            counts = report["scenes"]["scene"]["split_counts"][split]
            self.assertEqual(counts["trajectory_counts_by_target"], {"a": 0, "b": 0})
            self.assertEqual(counts["initial_state_counts_by_target"], {"a": 0, "b": 0})
        self.assertEqual(report["scenes"]["empty"]["train_initial_state_counts"], {"a": 0, "b": 0})

    def test_pair_boundaries_and_own_observation_references(self):
        rows = []
        for scene in ("scene", "other"):
            for split in ("train", "validation", "test"):
                for phase in ("approach", "pregrasp"):
                    for target in "ab":
                        for index in range(2):
                            identifier = "_".join((scene, split, phase, target, str(index)))
                            rows.append(window(identifier, target, scene, split, phase,
                                               observation_reference="observation_" + identifier))
        _, pairs, _ = build_pairs(rows, {scene: catalog("a", "b") for scene in ("scene", "other")})
        by_id = {row["window_id"]: row for row in rows}
        counts = Counter()
        for pair in pairs:
            if pair["pair_type"] == "instruction_swap":
                continue
            positive, negative = by_id[pair["positive_window_id"]], by_id[pair["negative_window_id"]]
            for key in ("scene_id", "split", "phase"):
                self.assertEqual(positive[key], negative[key])
            self.assertNotEqual((positive["source_id"], positive["trajectory_id"]),
                                (negative["source_id"], negative["trajectory_id"]))
            self.assertNotEqual(positive["observation_reference"], negative["observation_reference"])
            counts[positive["window_id"]] += 1
        self.assertEqual(set(counts.values()), {2})

    def test_shared_context_uses_the_same_cross_trajectory_budget_and_type(self):
        rows = [window(target, target, split_group_id="scene/g") for target in "abc"]
        expected = build_pairs(rows, self.catalogs, min_train_trajectories=1, max_cross_negatives=1)
        for row in rows:
            row["context_key"] = "shared_history"
        actual = build_pairs(rows, self.catalogs, min_train_trajectories=1, max_cross_negatives=1)
        self.assertEqual(actual, expected)
        _, pairs, report = actual
        self.assertEqual(Counter(pair["pair_type"] for pair in pairs),
                         {"instruction_swap": 6, "cross_trajectory": 3})
        self.assertEqual({name: count for name, count in report["counts"].items() if name.endswith("_pairs")},
                         {"instruction_swap_pairs": 6, "cross_trajectory_pairs": 3})

    def test_excludes_other_targets_from_the_same_trajectory(self):
        rows = [window("a", "a", trajectory_id="shared", split_group_id="scene/g"),
                window("b", "b", trajectory_id="shared", split_group_id="scene/g")]
        _, pairs, _ = build_pairs(rows, self.catalogs, min_train_trajectories=1)
        self.assertEqual([pair["pair_type"] for pair in pairs], ["instruction_swap"] * 4)

    def test_deterministic_under_input_and_catalog_reordering_without_mutation(self):
        original = copy.deepcopy((self.rows, self.catalogs))
        expected = build_pairs(self.rows, self.catalogs)
        actual = build_pairs(list(reversed(self.rows)), {"scene": catalog("c", "b", "a")})
        self.assertEqual(expected, actual)
        self.assertEqual((self.rows, self.catalogs), original)

    def test_unequal_classes_rotate_targets_and_do_not_duplicate_pairs(self):
        rows = [window("a{}".format(i), "a") for i in range(8)]
        rows += [window("b", "b"), window("c", "c")]
        _, pairs, _ = build_pairs(rows, self.catalogs, min_train_trajectories=1, max_cross_negatives=20)
        action_pairs = [pair for pair in pairs if pair["pair_type"] != "instruction_swap"]
        counts = Counter(pair["positive_window_id"] for pair in action_pairs)
        self.assertEqual(counts["a0"], 2)
        self.assertEqual(counts["b"], 9)
        self.assertEqual(len({pair["pair_id"] for pair in pairs}), len(pairs))
        _, limited, _ = build_pairs(rows, self.catalogs, min_train_trajectories=1, max_cross_negatives=2)
        by_id = {row["window_id"]: row for row in rows}
        for positive in ("b", "c"):
            targets = {by_id[pair["negative_window_id"]]["window_target_object"] for pair in limited
                       if pair["positive_window_id"] == positive and pair["pair_type"] != "instruction_swap"}
            self.assertEqual(targets, set("abc") - {positive})

    def test_zero_cross_budget_empty_data_and_uncatalogued_targets(self):
        _, pairs, _ = build_pairs(self.rows, self.catalogs, max_cross_negatives=0)
        self.assertEqual({pair["pair_type"] for pair in pairs}, {"instruction_swap"})
        matches, pairs, report = build_pairs([], self.catalogs)
        self.assertEqual((matches, pairs), ([], []))
        self.assertTrue(report["warnings"])
        _, _, report = build_pairs([window("unknown", "outside")], self.catalogs, min_train_trajectories=1)
        self.assertEqual(report["scenes"]["scene"]["unsupported_windows_by_target"], {"outside": 1})

    def test_invalid_contract_and_split_leakage_are_rejected(self):
        cases = [self.rows + [self.rows[0]],
                 [window("one", "a", split="valid")],
                 [window("one", "a", label_weight=float("nan"))],
                 [window("one", "a", context_key=123)],
                 [window("one", "a", split_group_id="shared"),
                  window("two", "b", split="test", split_group_id="shared")]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                build_pairs(rows, self.catalogs)
        for options in ({"min_train_trajectories": 0}, {"max_cross_negatives": -1},
                        {"max_cross_negatives": 1.5}, {"seed": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_pairs(self.rows, self.catalogs, **options)
        with self.assertRaisesRegex(ValueError, "same scoring_prompt"):
            build_pairs(self.rows, {"scene": {"a": "pick this object", "b": "pick this object"}})


class VlmPairTests(unittest.TestCase):
    catalogs = {"scene": catalog("a", "b", "c")}

    @staticmethod
    def row(key, target, rivals, stage="approach_1", **extra):
        return window(key, target, phase="directed_motion", window_start=20,
                      vlm_opponents=rivals, vlm_stage=stage, **extra)

    def test_only_explicit_rivals_and_reciprocal_cross_comparisons(self):
        rows = [self.row("w1", "a", ["b"]),
                self.row("w2", "b", ["a", "c"]),
                self.row("w3", "b", ["c"]),
                self.row("w4", "c", ["a"])]
        original = copy.deepcopy(rows)
        options = dict(vlm=True, min_train_trajectories=1)
        matches, pairs, report = build_pairs(rows, self.catalogs, **options)
        self.assertEqual(rows, original)
        for row in rows:
            row["vlm_opponents"].reverse()
        self.assertEqual((matches, pairs, report), build_pairs(reversed(rows), self.catalogs, **options))
        lookup = {m["match_id"]: m for m in matches}
        expected = {(r["window_id"], obj) for r in rows for obj in r["vlm_opponents"]}
        self.assertEqual(len(matches), len(rows) + len(expected))
        self.assertEqual({(m["window_id"], m["scoring_object_id"]) for m in matches
                          if m["match_label"] == 0}, expected)
        swaps = {(p["positive_window_id"], lookup[p["negative_match_id"]]["scoring_object_id"])
                 for p in pairs if p["pair_type"] == "instruction_swap"}
        self.assertEqual(swaps, expected)
        cross = [(p["positive_window_id"], p["negative_window_id"])
                 for p in pairs if p["pair_type"] == "cross_trajectory"]
        self.assertEqual(cross, [("w1", "w2"), ("w2", "w1")])
        self.assertEqual(report["counts"]["cross_trajectory_pairs"], 2)
        self.assertEqual(report["counts"]["instruction_swap_pairs"], 5)

    def test_no_cross_stage_split_variant_or_trajectory_leakage(self):
        rows = [self.row("a", "a", ["b"], split_group_id="scene/g", trajectory_id="shared"),
                self.row("b", "b", ["a"], split_group_id="scene/g", trajectory_id="shared"),
                self.row("retry", "b", ["a"], stage="retry_0"),
                self.row("later", "b", ["a"], stage="approach_2"),
                self.row("val", "b", ["a"], split="validation"),
                self.row("variant_a", "a", ["b"], scene_variant_id="other", stage="retry_1"),
                self.row("variant_b", "b", ["a"], scene_variant_id="other")]
        _, pairs, report = build_pairs(rows, dict(self.catalogs, other=catalog("a", "b")),
                                       min_train_trajectories=1, vlm=True)
        self.assertEqual(len(pairs), len(rows))
        self.assertEqual({p["pair_type"] for p in pairs}, {"instruction_swap"})
        self.assertEqual(report["split_counts"]["validation"]["instruction_swap_pairs"], 1)
        counts = report["scenes"]["scene"]["split_counts"]["train"]
        self.assertEqual((counts["instruction_swap_pairs"], counts["cross_trajectory_pairs"]), (4, 0))
        self.assertTrue(any("no reciprocal VLM" in message for message in report["warnings"]))

    def test_rare_winner_and_opponent_create_swaps_without_relaxing_cross_support(self):
        rows = [self.row("a0", "a", ["b", "c"]), self.row("a1", "a", ["b"]),
                self.row("b0", "b", ["a"]), self.row("b1", "b", ["a"]),
                self.row("c0", "c", ["a"]), self.row("vc", "c", ["a"], split="validation"),
                self.row("va", "a", ["c"], split="validation")]
        matches, pairs, report = build_pairs(rows, self.catalogs, vlm=True, max_cross_negatives=1)
        self.assertEqual(report["active_objects"]["scene"], ["a", "b"])
        self.assertEqual({m["window_id"] for m in matches}, {r["window_id"] for r in rows})
        self.assertEqual({m["match_label"] for m in matches if m["scoring_object_id"] == "c"}, {0, 1})
        self.assertEqual(report["counts"]["supported_windows"], 7)
        self.assertEqual(report["split_counts"]["validation"]["supported_windows"], 2)
        self.assertEqual(Counter(p["pair_type"] for p in pairs), {"instruction_swap": 8, "cross_trajectory": 4})
        self.assertEqual(report["split_counts"]["validation"]["pairs"], 2)
        self.assertEqual({p["positive_window_id"] for p in pairs if p["pair_type"] == "cross_trajectory"},
                         {"a0", "a1", "b0", "b1"})
        only, swaps, _ = build_pairs(rows, self.catalogs, vlm=True, max_cross_negatives=0)
        self.assertEqual(only, matches)
        self.assertEqual(swaps, [p for p in pairs if p["pair_type"] == "instruction_swap"])

    def test_context_matching_is_reciprocal_bounded_and_ignores_outcomes(self):
        rows = [self.row("a", "a", ["b"]), self.row("far", "b", ["a"]), self.row("near", "b", ["a"])]
        contexts = {k: {"rgb": [0.], "relative_mm": {"a": [p, 0., 0.], "b": [300., 0., 0.]}}
                    for k, p in (("a", 100.), ("far", 300.), ("near", 101.))}

        def edges():
            _, pairs, _ = build_pairs(rows, self.catalogs, vlm=True, min_train_trajectories=1,
                                      max_cross_negatives=1, start_contexts=contexts)
            return {(p["positive_window_id"], p["negative_window_id"]) for p in pairs
                    if p["pair_type"] == "cross_trajectory"}

        self.assertEqual(edges(), {("a", "near"), ("near", "a")})
        contexts["near"]["gain_mm"] = {"a": -999., "b": 999.}
        self.assertEqual(edges(), {("a", "near"), ("near", "a")})
        contexts["near"]["rgb"] = [1.]
        self.assertEqual(edges(), {("a", "far"), ("far", "a")})

    def test_same_layout_cannot_pool_training_counts_across_tasks(self):
        rows = [self.row(task + target, target, [other], task_key=task)
                for task in ("first", "second") for target, other in (("a", "b"), ("b", "a"))]
        _, pairs, report = build_pairs(rows, self.catalogs, vlm=True)
        self.assertEqual(report["active_objects"]["scene"], [])
        self.assertEqual(Counter(p["pair_type"] for p in pairs), {"instruction_swap": 4})

    def test_rejects_malformed_evidence_even_for_unsupported_windows(self):
        valid = self.row("w1", "a", ["b"])
        invalid = [{"vlm_opponents": rivals} for rivals in
                   (None, [], "b", ["a"], ["b", "b"], ["unknown"], [12])]
        invalid.extend([{"vlm_stage": ""}, {"vlm_stage": None}, {"phase": "target_selection"},
                        {"window_start": -1}, {"window_target_object": "unknown"}])
        for overrides in invalid:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                build_pairs([dict(valid, **overrides)], self.catalogs, vlm=True)
        for key in ("vlm_stage", "vlm_opponents", "window_start"):
            with self.subTest(missing=key), self.assertRaises(ValueError):
                build_pairs([{k: v for k, v in valid.items() if k != key}], self.catalogs, vlm=True)


if __name__ == "__main__":
    unittest.main()
