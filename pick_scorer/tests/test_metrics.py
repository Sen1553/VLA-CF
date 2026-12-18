"""Preference-metric contracts, without model or tensor-library dependencies."""

import copy
import json
import math
import unittest

from pick_scorer.metrics import aggregate_pair_metrics


def record(identifier, margin=1.0, **extra):
    row = {
        "pair_id": identifier,
        "pair_type": "instruction_swap",
        "scene_id": "scene",
        "target_object_id": "bbq_sauce_1",
        "phase": "pregrasp",
        "split_group_id": "initial_0",
        "trajectory_id": "demo_0",
        "positive_score": margin,
        "negative_score": 0.0,
    }
    row.update(extra)
    return row


class PairMetricsTest(unittest.TestCase):
    def test_task_scoped_targets_do_not_merge_reused_instance_names(self):
        rows = [record(str(i), task_key="spatial", target_object_id="bowl_1") for i in range(3)]
        rows.append(record("ood", task_key="ood", target_object_id="bowl_1", margin=-1.))
        metrics = aggregate_pair_metrics(rows)
        self.assertEqual(metrics["pair_accuracy"], .75)
        self.assertEqual(metrics["macro_type_target_accuracy"], .5)
        self.assertEqual(metrics["by_task"]["ood"]["count"], 1)
        self.assertEqual(metrics["by_target"]["spatial::bowl_1"]["count"], 3)

    def test_tie_credit_margin_and_softplus_loss(self):
        rows = [record("positive", positive_score=2.0, negative_score=1.0),
                record("negative", margin=-1.0),
                record("tie", positive_score=0.3, negative_score=0.3)]
        result = aggregate_pair_metrics(rows)
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["tie_count"], 1)
        self.assertEqual(result["pair_accuracy"], 0.5)
        self.assertEqual(result["mean_margin"], 0.0)
        expected = (math.log1p(math.exp(-1)) + math.log1p(math.exp(1)) + math.log(2)) / 3
        self.assertAlmostEqual(result["mean_loss"], expected)
        self.assertEqual(result["macro_target_accuracy"], 0.5)
        self.assertEqual(result["macro_type_target_accuracy"], 0.5)
        self.assertEqual(result["macro_initial_state_accuracy"], 0.5)

    def test_unequal_target_counts_do_not_determine_macro_accuracy(self):
        rows = [record("bbq_{}".format(i)) for i in range(79)]
        rows += [record("salad_{}".format(i), margin=-1.0, target_object_id="salad_dressing_1")
                 for i in range(21)]
        result = aggregate_pair_metrics(rows)
        self.assertAlmostEqual(result["pair_accuracy"], 0.79)
        self.assertEqual(result["macro_target_accuracy"], 0.5)
        self.assertEqual(result["macro_type_target_accuracy"], 0.5)
        self.assertEqual(result["by_target"]["bbq_sauce_1"]["count"], 79)
        self.assertEqual(result["by_target"]["salad_dressing_1"]["pair_accuracy"], 0.0)

    def test_type_target_cells_and_phase_summaries_are_explicit(self):
        rows = [record("bbq_{}".format(i)) for i in range(79)]
        rows += [record("salad_{}".format(i), margin=-1.0, target_object_id="salad_dressing_1")
                 for i in range(21)]
        rows += [record("cross_bbq", margin=-1.0, pair_type="cross_trajectory", phase="grasp"),
                 record("cross_salad", target_object_id="salad_dressing_1",
                        pair_type="cross_trajectory", phase="grasp")]
        result = aggregate_pair_metrics(rows)
        self.assertAlmostEqual(result["pair_accuracy"], 80 / 102)
        self.assertAlmostEqual(result["macro_target_accuracy"], (79 / 80 + 1 / 22) / 2)
        self.assertEqual(result["macro_type_target_accuracy"], 0.5)
        self.assertEqual(result["by_pair_type"]["cross_trajectory"]["count"], 2)
        self.assertEqual(result["by_phase"]["grasp"]["pair_accuracy"], 0.5)
        self.assertEqual(result["by_phase"]["pregrasp"]["count"], 100)
        self.assertEqual(result["by_type_target"]["cross_trajectory"]["bbq_sauce_1"]["pair_accuracy"], 0.0)
        self.assertEqual(result["by_type_target"]["cross_trajectory"]["salad_dressing_1"]["pair_accuracy"], 1.0)

    def test_missing_type_target_cells_are_omitted_and_observed_cells_equal_weight(self):
        rows = [record("one"),
                record("two", margin=-1.0, pair_type="cross_trajectory"),
                record("three", margin=-1.0, pair_type="cross_trajectory", target_object_id="salad_dressing_1")]
        result = aggregate_pair_metrics(rows)
        self.assertAlmostEqual(result["macro_type_target_accuracy"], 1 / 3)
        self.assertNotIn("salad_dressing_1", result["by_type_target"]["instruction_swap"])

    def test_initial_states_are_scene_scoped_and_not_weighted_by_pair_count(self):
        rows = [record("win_{}".format(i), scene_id="scene_a", split_group_id="shared") for i in range(3)]
        rows += [record("loss", margin=-1.0, scene_id="scene_b", split_group_id="shared")]
        rows += [record("tie_{}".format(i), margin=0.0, scene_id="scene_a", split_group_id="another")
                 for i in range(2)]
        result = aggregate_pair_metrics(rows)
        self.assertAlmostEqual(result["pair_accuracy"], 4 / 6)
        self.assertEqual(result["macro_initial_state_accuracy"], 0.5)
        self.assertEqual(result["by_initial_state"]["scene_a"]["shared"]["count"], 3)
        self.assertEqual(result["by_initial_state"]["scene_b"]["shared"]["count"], 1)

    def test_empty_input_has_no_invented_accuracy_or_loss(self):
        result = aggregate_pair_metrics(iter(()))
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["tie_count"], 0)
        for key in ("pair_accuracy", "mean_margin", "mean_loss", "macro_target_accuracy",
                    "macro_type_target_accuracy", "macro_initial_state_accuracy"):
            self.assertIsNone(result[key])
        for key in ("by_pair_type", "by_target", "by_phase", "by_type_target", "by_initial_state"):
            self.assertEqual(result[key], {})
        json.dumps(result, allow_nan=False)

    def test_stable_loss_and_average_for_large_finite_margins(self):
        result = aggregate_pair_metrics([record("large_win", margin=1000.0),
                                         record("large_loss", margin=-1000.0)])
        self.assertEqual(result["mean_margin"], 0.0)
        self.assertEqual(result["mean_loss"], 500.0)
        very_large = aggregate_pair_metrics([record("a", margin=-1e308), record("b", margin=-1e308)])
        self.assertEqual(very_large["mean_margin"], -1e308)
        self.assertEqual(very_large["mean_loss"], 1e308)
        json.dumps(very_large, allow_nan=False)

    def test_ties_are_exact_not_an_implicit_margin_tolerance(self):
        result = aggregate_pair_metrics([record("tiny_positive", margin=1e-15),
                                         record("tiny_negative", margin=-1e-15),
                                         record("signed_zero", positive_score=-0.0)])
        self.assertEqual(result["tie_count"], 1)
        self.assertEqual(result["pair_accuracy"], 0.5)

    def test_duplicate_pair_ids_are_rejected_even_with_different_metadata(self):
        with self.assertRaisesRegex(ValueError, "Duplicate pair_id"):
            aggregate_pair_metrics([record("same"), record("same", phase="grasp", margin=-1.0)])

    def test_invalid_scores_and_unrepresentable_difference_are_rejected(self):
        for key in ("positive_score", "negative_score"):
            for value in (float("nan"), float("inf"), -float("inf"), True, "1", None, [1]):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    aggregate_pair_metrics([record("invalid", **{key: value})])
        with self.assertRaisesRegex(ValueError, "positive_score - negative_score"):
            aggregate_pair_metrics([record("overflow", positive_score=1e308, negative_score=-1e308)])

    def test_missing_fields_and_invalid_identifiers_are_rejected(self):
        for field in record("example"):
            row = record("example")
            del row[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                aggregate_pair_metrics([row])
        for field in ("pair_id", "pair_type", "scene_id", "target_object_id", "phase",
                      "split_group_id", "trajectory_id"):
            for value in ("", "  ", 0, None):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    aggregate_pair_metrics([record("example", **{field: value})])
        with self.assertRaisesRegex(ValueError, "mapping"):
            aggregate_pair_metrics([42])

    def test_generator_input_is_unchanged_and_output_is_order_independent(self):
        rows = [record("a", phase="approach"),
                record("b", margin=-1.0, pair_type="cross_trajectory", target_object_id="salad_dressing_1"),
                record("c", margin=0.0, scene_id="another_scene")]
        before = copy.deepcopy(rows)
        result = aggregate_pair_metrics(row for row in rows)
        self.assertEqual(rows, before)
        self.assertEqual(result, aggregate_pair_metrics(reversed(rows)))
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
