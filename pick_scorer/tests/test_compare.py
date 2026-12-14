"""Saved-result comparisons must not silently compare different evaluations."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from pick_scorer.compare import load_evaluation, main
from pick_scorer.reporting import pair_fingerprint


def saved_result(ablate=False):
    cell = {"count": 1, "pair_accuracy": 1.0, "mean_loss": 0.01}
    return {
        "checkpoint_epoch": 2, "action_mode": "full", "feature_cache_sha256": "same-cache",
        "metrics": {
            "split": "validation", "ablate_actions": ablate, "count": 1,
            "macro_type_target_accuracy": 1.0, "macro_type_target_loss": 0.01,
            "by_pair_type": {"instruction_swap": cell},
            "by_type_target": {"instruction_swap": {"salad": cell}},
        },
    }


class ComparisonFilesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.record = {"pair_id": "p1", "pair_type": "instruction_swap", "scene_id": "scene",
                       "target_object_id": "salad", "phase": "approach", "split_group_id": "init1",
                       "trajectory_id": "source:demo1", "positive_score": 2.0, "negative_score": 0.0}

    def write_result(self, name, value, records=None):
        path = self.directory / name
        path.write_text(json.dumps(value), encoding="utf-8")
        if records is not None:
            path.with_name(path.stem + "_pairs.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return path

    def test_legacy_result_recovers_pair_identity_from_companion(self):
        path = self.write_result("full.json", saved_result(), [self.record])
        loaded = load_evaluation(path)
        self.assertEqual(loaded["pair_set_sha256"], pair_fingerprint([self.record]))
        # Reading does not rewrite users' existing results.
        self.assertNotIn("pair_set_sha256", json.loads(path.read_text(encoding="utf-8")))

    def test_companion_count_mismatch_is_rejected(self):
        path = self.write_result("full.json", saved_result(), [])
        with self.assertRaisesRegex(ValueError, "count differs"):
            load_evaluation(path)

    def test_companion_identity_mismatch_is_rejected(self):
        result = dict(saved_result(), pair_set_sha256="different-pairs")
        path = self.write_result("full.json", result, [self.record])
        with self.assertRaisesRegex(ValueError, "provenance differs"):
            load_evaluation(path)

    def test_cli_reads_old_results_without_checkpoint_or_cache(self):
        full = self.write_result("full.json", saved_result())
        ablated = self.write_result("zero.json", saved_result(True))
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            main(["--full", str(full), "--ablated", str(ablated)])
        self.assertIn("100.00%", stdout.getvalue())
        self.assertIn("validation", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
