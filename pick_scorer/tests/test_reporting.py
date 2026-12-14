"""Presentation and compatibility checks using explicit synthetic metrics."""

import copy
import unittest

from pick_scorer.reporting import (
    format_comparison, format_evaluation, format_training_epoch, pair_fingerprint,
)


def fixture(ablated=False, strong_identity=True):
    # Deliberately imbalanced target counts; raw and balanced accuracy differ.
    cells = {
        "instruction_swap": {
            "bbq": {"count": 8, "pair_accuracy": 1.0, "mean_loss": 0.1},
            "salad": {"count": 2, "pair_accuracy": 0.0, "mean_loss": 0.9},
        },
        "cross_trajectory": {
            "bbq": {"count": 16, "pair_accuracy": 1.0, "mean_loss": 0.2},
            "salad": {"count": 4, "pair_accuracy": 1.0, "mean_loss": 0.4},
        },
    }
    metrics = {
        "count": 30, "split": "validation", "ablate_actions": ablated,
        "macro_type_target_accuracy": 0.75, "macro_type_target_loss": 0.4,
        "pair_accuracy": 28 / 30,
        "by_type_target": cells,
        "by_pair_type": {
            "instruction_swap": {"count": 10, "pair_accuracy": 0.8, "mean_loss": 0.26},
            "cross_trajectory": {"count": 20, "pair_accuracy": 1.0, "mean_loss": 0.24},
        },
        "by_phase": {"approach": {"count": 30, "pair_accuracy": 28 / 30, "mean_loss": 0.25}},
        "by_initial_state": {"private-scene-hash": {"unused": "hidden"}},
    }
    result = {"checkpoint_epoch": 2, "action_mode": "full", "feature_cache_sha256": "cache-hash", "metrics": metrics}
    if strong_identity:
        result.update(checkpoint_sha256="checkpoint-hash", preferences_fingerprint="indices-hash", pair_set_sha256="pairs-hash")
    return result


class ReportingTest(unittest.TestCase):
    def test_compact_evaluation_uses_target_balanced_type_metrics(self):
        result = fixture()
        before = copy.deepcopy(result)
        text = format_evaluation(result)
        self.assertIn("balanced_acc=75.00%", text)
        self.assertIn("balanced_loss=0.400000", text)
        line = next(line for line in text.splitlines() if line.startswith("instruction_swap"))
        self.assertIn("50.00%", line)
        self.assertIn("0.500000", line)
        self.assertIn("target-balanced", line)
        for hidden in ("cache-hash", "checkpoint-hash", "private-scene-hash", "approach"):
            self.assertNotIn(hidden, text)
        self.assertEqual(result, before)

    def test_inference_mask_is_distinct_from_training_mode(self):
        text = format_evaluation(fixture(ablated=True))
        self.assertIn("trained_mode=full", text)
        self.assertIn("masked (normalized action values set to zero)", text)
        result = fixture()
        result["action_mode"] = "none"
        self.assertIn("observation-only", format_evaluation(result))

    def test_masking_comparison_keeps_the_state_mode_fixed(self):
        normal, masked = fixture(), fixture(ablated=True)
        self.assertIn("state_mode=full", format_evaluation(normal))  # Older metadata.
        normal["state_mode"] = "none"
        self.assertIn("state_mode=none", format_evaluation(normal))
        with self.assertRaisesRegex(ValueError, "state_mode"):
            format_comparison(normal, masked)
        masked["state_mode"] = "none"
        self.assertIn("state_mode=none", format_comparison(normal, masked))

    def test_details_are_explicitly_raw_phase_metrics(self):
        text = format_evaluation(fixture(), details=True)
        self.assertIn("Phase breakdown (raw pair averages)", text)
        self.assertIn("approach", text)

    def test_legacy_type_fallback_is_labeled_raw_not_balanced(self):
        result = fixture()
        result["metrics"].pop("by_type_target")
        line = next(line for line in format_evaluation(result).splitlines() if line.startswith("instruction_swap"))
        self.assertIn("80.00%", line)
        self.assertIn("raw", line)
        self.assertNotIn("target-balanced", line)

    def test_missing_macro_metrics_are_derived_only_from_available_cells(self):
        result = fixture()
        result["metrics"].pop("macro_type_target_accuracy")
        result["metrics"].pop("macro_type_target_loss")
        self.assertIn("balanced_acc=75.00%", format_evaluation(result))
        result["metrics"].pop("by_type_target")
        text = format_evaluation(result)
        self.assertIn("balanced_acc=N/A", text)
        self.assertIn("balanced_loss=N/A", text)
        self.assertNotIn("balanced_acc=0.00%", text)

    def test_missing_cell_loss_does_not_drop_target_or_replace_with_zero(self):
        result = fixture()
        result["metrics"].pop("macro_type_target_loss")
        result["metrics"]["by_type_target"]["instruction_swap"]["salad"]["mean_loss"] = None
        text = format_evaluation(result)
        self.assertIn("balanced_loss=N/A", text)

    def test_training_line_separates_objective_and_validation_loss(self):
        text = format_training_epoch(2, 0.0274, fixture()["metrics"], True, 0, 8)
        self.assertIn("Epoch 002", text)
        self.assertIn("train_objective=0.027400", text)
        self.assertIn("val_bal_loss=0.400000", text)
        self.assertIn("val_bal_acc=75.00%", text)
        self.assertIn("wait=0/8 | BEST", text)
        self.assertNotIn("BEST", format_training_epoch(3, 0.02, fixture()["metrics"], False, 1, 8))

    def test_comparison_accuracy_deltas_use_percentage_points_and_loss_sign(self):
        normal, masked = fixture(), fixture(ablated=True)
        masked["metrics"]["macro_type_target_accuracy"] = 0.5
        masked["metrics"]["macro_type_target_loss"] = 0.3
        text = format_comparison(normal, masked)
        self.assertIn("+25.00 pp", text)
        self.assertIn("+0.100000", text)
        self.assertIn("positive loss delta means masking lowered loss", text)
        self.assertIn("Identity checked", text)
        self.assertIn("not proof", text)

    def test_equal_accuracy_lower_masked_loss_does_not_claim_guidance_effect(self):
        normal, masked = fixture(), fixture(ablated=True)
        masked["metrics"]["macro_type_target_loss"] = 0.2
        text = format_comparison(normal, masked)
        self.assertIn("+0.00 pp", text)
        self.assertIn("no positive action contribution", text)
        self.assertIn("online grasping", text)

    def test_legacy_metadata_comparison_has_identity_limit(self):
        text = format_comparison(fixture(strong_identity=False), fixture(ablated=True, strong_identity=False))
        self.assertIn("Identity check LIMITED", text)
        self.assertIn("cannot be fully verified", text)
        self.assertNotIn("Identity checked:", text)

    def test_new_identity_mismatch_or_one_sided_field_is_rejected(self):
        for key in ("checkpoint_sha256", "preferences_fingerprint", "pair_set_sha256", "feature_cache_sha256"):
            with self.subTest(key=key):
                masked = fixture(ablated=True)
                masked[key] = "different"
                with self.assertRaisesRegex(ValueError, key):
                    format_comparison(fixture(), masked)
        for key in ("checkpoint_sha256", "preferences_fingerprint", "pair_set_sha256"):
            with self.subTest(missing=key):
                masked = fixture(ablated=True)
                masked.pop(key)
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    format_comparison(fixture(), masked)

    def test_split_epoch_count_and_group_changes_are_rejected(self):
        for location, key, value in (("metrics", "split", "test"), (None, "checkpoint_epoch", 3),
                                     ("metrics", "count", 31)):
            with self.subTest(key=key):
                masked = fixture(ablated=True)
                (masked if location is None else masked[location])[key] = value
                with self.assertRaisesRegex(ValueError, key):
                    format_comparison(fixture(), masked)
        masked = fixture(ablated=True)
        masked["metrics"]["by_type_target"]["instruction_swap"]["salad"]["count"] = 3
        with self.assertRaisesRegex(ValueError, "group counts"):
            format_comparison(fixture(), masked)

    def test_reversed_mask_inputs_empty_and_observation_only_model_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "in that order"):
            format_comparison(fixture(ablated=True), fixture())
        masked = fixture(ablated=True)
        masked["metrics"]["count"] = 0
        with self.assertRaisesRegex(ValueError, "empty"):
            format_comparison(fixture(), masked)
        normal, masked = fixture(), fixture(ablated=True)
        normal["action_mode"] = masked["action_mode"] = "none"
        with self.assertRaisesRegex(ValueError, "full-action"):
            format_comparison(normal, masked)

    def test_nonfinite_metrics_cannot_be_rendered_as_valid_results(self):
        result = fixture()
        result["metrics"]["macro_type_target_loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            format_evaluation(result)


class FingerprintTest(unittest.TestCase):
    @staticmethod
    def records():
        return [{"pair_id": str(i), "pair_type": "instruction_swap", "scene_id": "scene",
                 "target_object_id": "bbq", "phase": "approach", "split_group_id": "init",
                 "trajectory_id": "source:demo", "positive_score": float(i), "negative_score": -1.}
                for i in range(2)]

    def test_fingerprint_ignores_scores_and_order_but_tracks_identity(self):
        records = self.records()
        original = pair_fingerprint(records)
        records.reverse()
        records[0]["positive_score"] = 99.
        self.assertEqual(original, pair_fingerprint(records))
        records[0]["phase"] = "grasp"
        self.assertNotEqual(original, pair_fingerprint(records))
        self.assertEqual(len(original), 64)

    def test_duplicate_and_missing_pair_metadata_are_rejected(self):
        records = self.records()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pair_fingerprint(records + [records[0]])
        records[0].pop("trajectory_id")
        with self.assertRaisesRegex(ValueError, "trajectory_id"):
            pair_fingerprint(records)


if __name__ == "__main__":
    unittest.main()
